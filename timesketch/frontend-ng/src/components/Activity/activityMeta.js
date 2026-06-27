/*
Copyright 2026 Google Inc. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Presentation metadata for each activity type, shared by the feed items and
// the type filter. Colors use the Vuetify 2 material-color format (space
// separated), valid both as the `color` prop and as a background utility class.
export const TYPE_META = {
  comment: {
    verb: 'commented on an event',
    icon: 'mdi-comment-text-outline',
    color: 'blue',
    label: 'Comments',
  },
  star: {
    verb: 'starred an event',
    icon: 'mdi-star',
    color: 'amber darken-2',
    label: 'Stars',
  },
  label: {
    verb: 'labeled an event',
    icon: 'mdi-tag-outline',
    color: 'teal',
    label: 'Labels',
  },
  fact: {
    verb: 'marked an event as a fact',
    icon: 'mdi-flag-variant',
    color: 'deep-purple',
    label: 'Facts',
  },
  saved_search: {
    verb: 'created a saved search',
    icon: 'mdi-magnify',
    color: 'indigo',
    label: 'Saved searches',
  },
  timeline_added: {
    verb: 'added a timeline',
    icon: 'mdi-timeline-plus-outline',
    color: 'green',
    label: 'Timelines',
  },
}

// Canonical display order for the activity type filter.
export const TYPE_ORDER = [
  'comment',
  'star',
  'label',
  'fact',
  'saved_search',
  'timeline_added',
]
