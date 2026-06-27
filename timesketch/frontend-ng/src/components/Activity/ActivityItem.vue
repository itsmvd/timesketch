<!--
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
-->
<template>
  <v-card
    outlined
    class="activity-card d-flex"
    :class="{ clickable: clickable }"
    :title="clickTitle"
    @click="onClick"
  >
    <!-- Accent column: a color-coded strip carrying the action-type icon so
         the kind of action is scannable at a glance. -->
    <div class="accent-col d-flex justify-center pt-3" :class="meta.color">
      <v-icon color="white" size="20">{{ meta.icon }}</v-icon>
    </div>

    <!-- Content -->
    <div class="flex-grow-1 pa-3" style="min-width: 0">
      <!-- Who + what -->
      <div class="d-flex align-center">
        <v-avatar size="24" color="grey lighten-1" class="mr-2">
          <span class="white--text" style="font-size: 11px">{{ username | initialLetter }}</span>
        </v-avatar>
        <span class="text-body-2" style="min-width: 0">
          <strong>{{ username }}</strong> {{ meta.verb }}<strong v-if="subject">&nbsp;{{ subject }}</strong>
        </span>
        <v-spacer></v-spacer>
        <span class="text-caption text--secondary ml-3 flex-shrink-0" :title="item.created_at | shortDateTime">
          {{ item.created_at | timeSince }}
        </span>
      </div>

      <!-- Comment body -->
      <div v-if="item.type === 'comment' && item.comment" class="comment-body mt-2 px-3 py-2 text-body-2">
        {{ item.comment }}
      </div>

      <!-- Label chip -->
      <div v-if="item.type === 'label' && item.label" class="mt-2">
        <v-chip x-small label outlined :color="meta.color">{{ item.label | formatLabelText }}</v-chip>
      </div>

      <!-- Timeline context: only shown when the sketch has more than one
           timeline, otherwise it is just repeated noise. -->
      <div
        v-if="showTimelineContext"
        class="text-caption text--secondary mt-1 d-flex align-center"
      >
        <v-icon x-small class="mr-1">mdi-timeline-outline</v-icon>
        {{ item.event.timeline_name }}
      </div>
    </div>

    <!-- Trailing affordance: makes it obvious the whole card opens the target. -->
    <div v-if="clickable" class="go-col d-flex align-center justify-center">
      <v-icon small class="go-icon">mdi-chevron-right</v-icon>
    </div>
  </v-card>
</template>

<script>
import { TYPE_META } from './activityMeta.js'

export default {
  name: 'ActivityItem',
  props: {
    item: {
      type: Object,
      required: true,
    },
    // True when the sketch has more than one timeline; controls whether the
    // (otherwise redundant) timeline name is shown on event activities.
    multipleTimelines: {
      type: Boolean,
      default: false,
    },
  },
  computed: {
    username() {
      return (this.item.user && this.item.user.username) || 'Unknown user'
    },
    meta() {
      return (
        TYPE_META[this.item.type] || {
          verb: 'performed an action',
          icon: 'mdi-circle-small',
          color: 'grey',
        }
      )
    },
    clickable() {
      return Boolean(
        (this.item.event && this.item.event.document_id) ||
        (this.item.view && this.item.view.id) ||
        this.item.type === 'timeline_added'
      )
    },
    // The named subject is folded into the sentence for saved searches and
    // added timelines (where the name is the point of the activity).
    subject() {
      if (this.item.type === 'saved_search' && this.item.view) {
        return this.item.view.name
      }
      if (this.item.type === 'timeline_added' && this.item.timeline) {
        return this.item.timeline.name
      }
      return ''
    },
    showTimelineContext() {
      return Boolean(this.multipleTimelines && this.item.event && this.item.event.timeline_name)
    },
    clickTitle() {
      if (!this.clickable) return ''
      if (this.item.event) return 'Open this event in Explore'
      if (this.item.type === 'saved_search') return 'Open this saved search'
      if (this.item.type === 'timeline_added') return 'Open in Explore'
      return ''
    },
  },
  methods: {
    onClick() {
      if (this.clickable) {
        this.$emit('open', this.item)
      }
    },
  },
}
</script>

<style scoped>
.activity-card {
  border-radius: 8px;
  overflow: hidden;
  transition: border-color 0.15s ease, background-color 0.15s ease;
}
.accent-col {
  width: 40px;
  flex-shrink: 0;
}
.comment-body {
  border-left: 3px solid rgba(127, 127, 127, 0.3);
  background: rgba(127, 127, 127, 0.06);
  border-radius: 0 4px 4px 0;
  white-space: pre-wrap;
  word-break: break-word;
}
.go-col {
  width: 36px;
  flex-shrink: 0;
}
.go-icon {
  opacity: 0.35;
  transition: opacity 0.15s ease, transform 0.15s ease;
}
.activity-card.clickable {
  cursor: pointer;
}
.activity-card.clickable:hover {
  background: rgba(127, 127, 127, 0.06);
  border-color: rgba(127, 127, 127, 0.5);
}
.activity-card.clickable:hover .go-icon {
  opacity: 0.9;
  transform: translateX(2px);
}
</style>
