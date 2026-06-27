# Copyright 2026 Google Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Activity resources for version 1 of the Timesketch API."""

import datetime
import logging

from flask import abort
from flask import jsonify
from flask_restful import Resource
from flask_restful import reqparse
from flask_login import login_required
from flask_login import current_user

from sqlalchemy.orm import joinedload

from timesketch.api.v1 import resources
from timesketch.lib.definitions import HTTP_STATUS_CODE_FORBIDDEN
from timesketch.lib.definitions import HTTP_STATUS_CODE_NOT_FOUND
from timesketch.models import db_session
from timesketch.models.sketch import Event
from timesketch.models.sketch import Sketch
from timesketch.models.sketch import Timeline
from timesketch.models.sketch import View

logger = logging.getLogger("timesketch.activity_api")

# Internal bookkeeping labels that should not be surfaced as user activity. The
# "__ts_comment" label is mirrored to OpenSearch when a comment is added and is
# never written to the SQL label table, but is skipped here defensively.
SKIP_LABELS = frozenset(["__ts_hidden", "__ts_comment"])


class SketchActivityResource(resources.ResourceMixin, Resource):
    """Resource for aggregated collaborator activity on a sketch."""

    DEFAULT_LIMIT = 500

    @login_required
    def get(self, sketch_id: int):
        """Handles GET request to the resource.

        Returns a chronological feed of attributed actions taken on a sketch:
        event comments, stars, labels and facts, saved searches that were
        created, and timelines that were added. Every item carries the user
        that performed it and when, so collaborators can see what each other
        has done on the sketch.

        Args:
            sketch_id: (int) Integer primary key for a sketch database model.

        Returns:
            A chronological (newest first) list of activity items in JSON
            (instance of flask.wrappers.Response).
        """
        sketch = Sketch.get_with_acl(sketch_id)
        if not sketch:
            abort(HTTP_STATUS_CODE_NOT_FOUND, "No sketch found with this ID.")
        if not sketch.has_permission(current_user, "read"):
            abort(
                HTTP_STATUS_CODE_FORBIDDEN,
                "User does not have read access controls on sketch.",
            )

        parser = reqparse.RequestParser()
        parser.add_argument(
            "limit", type=int, default=self.DEFAULT_LIMIT, location="args"
        )
        parser.add_argument("username", type=str, location="args")
        args = parser.parse_args()
        limit = args.get("limit") or self.DEFAULT_LIMIT
        username_filter = args.get("username")

        # Map a sketch's searchindex_id -> friendly index/timeline name so an
        # event annotation can reference where in the sketch it happened.
        timeline_map = {}
        for timeline in sketch.timelines:
            searchindex = timeline.searchindex
            if searchindex and searchindex.id not in timeline_map:
                timeline_map[searchindex.id] = {
                    "index_name": searchindex.index_name,
                    "timeline_name": timeline.name,
                }

        def _user_dict(user):
            if not user:
                return None
            return {"username": user.username}

        def _event_dict(searchindex_id, document_id):
            meta = timeline_map.get(searchindex_id, {})
            return {
                "searchindex_id": meta.get("index_name"),
                "document_id": document_id,
                "timeline_name": meta.get("timeline_name"),
            }

        items = []

        # Event comments.
        comment_rows = (
            db_session.query(Event.Comment, Event.searchindex_id, Event.document_id)
            .join(Event, Event.Comment.parent_id == Event.id)
            .filter(Event.sketch_id == sketch.id)
            .options(joinedload(Event.Comment.user))
            .all()
        )
        for comment, searchindex_id, document_id in comment_rows:
            items.append(
                {
                    "id": f"comment-{comment.id}",
                    "type": "comment",
                    "user": _user_dict(comment.user),
                    "created_at": comment.created_at,
                    "comment": comment.comment,
                    "label": None,
                    "event": _event_dict(searchindex_id, document_id),
                    "view": None,
                    "timeline": None,
                }
            )

        # Event labels: stars (__ts_star), facts (__ts_fact*) and named labels.
        label_rows = (
            db_session.query(Event.Label, Event.searchindex_id, Event.document_id)
            .join(Event, Event.Label.parent_id == Event.id)
            .filter(Event.sketch_id == sketch.id)
            .options(joinedload(Event.Label.user))
            .all()
        )
        for label, searchindex_id, document_id in label_rows:
            label_name = label.label or ""
            if label_name in SKIP_LABELS:
                continue
            if label_name == "__ts_star":
                item_type = "star"
            elif label_name.startswith("__ts_fact"):
                item_type = "fact"
            else:
                item_type = "label"
            items.append(
                {
                    "id": f"label-{label.id}",
                    "type": item_type,
                    "user": _user_dict(label.user),
                    "created_at": label.created_at,
                    "comment": None,
                    "label": label_name,
                    "event": _event_dict(searchindex_id, document_id),
                    "view": None,
                    "timeline": None,
                }
            )

        # Saved searches: named views. The unnamed view (name == "") is the
        # internal last-activity marker and is excluded.
        view_rows = (
            View.query.filter(
                View.sketch_id == sketch.id,
                View.name.isnot(None),
                View.name != "",
            )
            .options(joinedload(View.user))
            .all()
        )
        for view in view_rows:
            items.append(
                {
                    "id": f"view-{view.id}",
                    "type": "saved_search",
                    "user": _user_dict(view.user),
                    "created_at": view.created_at,
                    "comment": None,
                    "label": None,
                    "event": None,
                    "view": {"id": view.id, "name": view.name},
                    "timeline": None,
                }
            )

        # Timelines added to the sketch.
        timeline_rows = (
            Timeline.query.filter(Timeline.sketch_id == sketch.id)
            .options(joinedload(Timeline.user))
            .all()
        )
        for timeline in timeline_rows:
            items.append(
                {
                    "id": f"timeline-{timeline.id}",
                    "type": "timeline_added",
                    "user": _user_dict(timeline.user),
                    "created_at": timeline.created_at,
                    "comment": None,
                    "label": None,
                    "event": None,
                    "view": None,
                    "timeline": {"id": timeline.id, "name": timeline.name},
                }
            )

        if username_filter:
            items = [
                item
                for item in items
                if item["user"] and item["user"]["username"] == username_filter
            ]

        # Newest first. created_at can be None in rare cases; treat as oldest.
        items.sort(
            key=lambda item: item["created_at"] or datetime.datetime.min,
            reverse=True,
        )
        total = len(items)
        items = items[:limit]

        # Serialize datetimes to ISO 8601 strings for the client.
        for item in items:
            if item["created_at"]:
                item["created_at"] = item["created_at"].isoformat()

        meta = {"count": len(items), "total": total, "limit": limit}
        schema = {"meta": meta, "objects": items}
        return jsonify(schema)
