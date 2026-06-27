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
  <div class="pa-4">
    <div class="activity-content mx-auto">
      <!-- Header -->
      <div class="d-flex align-center mb-2">
        <div>
          <div class="text-h6">Activity</div>
          <div class="text-body-2 text--secondary">
            See what your collaborators have done on this sketch
          </div>
        </div>
        <v-spacer></v-spacer>
        <v-btn icon :loading="loading" title="Refresh" @click="loadActivity">
          <v-icon>mdi-refresh</v-icon>
        </v-btn>
      </div>

      <!-- Filters -->
      <v-card v-if="loaded && items.length" outlined class="pa-3 mb-4">
        <div class="d-flex flex-wrap align-center mb-1">
          <span class="text-caption text--secondary mr-2">Types</span>
          <v-chip
            v-for="t in typeFilters"
            :key="t.type"
            small
            class="ma-1"
            :color="isTypeSelected(t.type) ? t.color : ''"
            :text-color="isTypeSelected(t.type) ? 'white' : ''"
            :outlined="!isTypeSelected(t.type)"
            @click="toggleType(t.type)"
          >
            <v-icon left small>{{ t.icon }}</v-icon>
            {{ t.label }} ({{ t.count }})
          </v-chip>
        </div>
        <div class="d-flex flex-wrap align-center">
          <span class="text-caption text--secondary mr-2">People</span>
          <v-chip
            v-for="u in users"
            :key="u.username"
            small
            class="ma-1"
            :color="isUserSelected(u.username) ? 'primary' : ''"
            :text-color="isUserSelected(u.username) ? 'white' : ''"
            :outlined="!isUserSelected(u.username)"
            @click="toggleUser(u.username)"
          >
            <v-avatar left color="grey lighten-1">
              <span class="white--text" style="font-size: 10px">{{ u.username | initialLetter }}</span>
            </v-avatar>
            {{ u.username }} ({{ u.count }})
          </v-chip>
          <v-spacer></v-spacer>
          <v-switch
            v-model="hideMine"
            label="Hide my activity"
            color="primary"
            dense
            hide-details
            inset
            class="mt-0 pt-0 ml-2"
          ></v-switch>
        </div>
      </v-card>

      <!-- Loading -->
      <v-progress-linear v-if="loading && !loaded" indeterminate color="primary"></v-progress-linear>

      <!-- Error -->
      <v-alert v-if="error" type="error" text class="mb-4">
        Could not load activity. Try refreshing.
      </v-alert>

      <!-- Empty: no activity at all -->
      <div v-if="loaded && !items.length && !error" class="text-center" style="padding: 48px 0">
        <v-img src="/dist/empty-state.png" max-height="100" max-width="300" class="mx-auto"></v-img>
        <div style="font-size: 1.4em" class="mt-3">No activity yet</div>
        <div class="text-body-2 text--secondary">
          Stars, comments, labels, saved searches and added timelines will show up here.
        </div>
      </div>

      <!-- Empty: everything filtered out -->
      <div
        v-else-if="loaded && items.length && !filteredItems.length"
        class="text-center text--secondary"
        style="padding: 48px 0"
      >
        No activity matches the current filters.
      </div>

      <!-- Feed -->
      <template v-else>
        <div v-for="group in groupedItems" :key="group.key" class="mb-5">
          <div class="text-overline text--secondary mb-2 px-1">{{ group.label }}</div>
          <div class="d-flex flex-column" style="gap: 8px">
            <activity-item
              v-for="item in group.items"
              :key="item.id"
              :item="item"
              :multiple-timelines="multipleTimelines"
              @open="openItem"
            ></activity-item>
          </div>
        </div>
      </template>
    </div>
  </div>
</template>

<script>
import ApiClient from '../utils/RestApiClient.js'
import EventBus from '../event-bus.js'
import dayjs from '@/plugins/dayjs'
import ActivityItem from '../components/Activity/ActivityItem.vue'
import { TYPE_META, TYPE_ORDER } from '../components/Activity/activityMeta.js'

export default {
  name: 'ActivityView',
  components: {
    ActivityItem,
  },
  props: ['sketchId'],
  data() {
    return {
      items: [],
      loading: false,
      loaded: false,
      error: false,
      selectedTypes: [],
      selectedUsers: [],
      hideMine: false,
    }
  },
  computed: {
    currentUser() {
      return this.$store.state.currentUser
    },
    currentRouteName() {
      return this.$route.name
    },
    multipleTimelines() {
      // Count distinct timelines referenced by event activities; when there is
      // only one, the timeline name is redundant noise and is hidden.
      const names = new Set()
      for (const item of this.items) {
        if (item.event && item.event.timeline_name) {
          names.add(item.event.timeline_name)
        }
      }
      return names.size > 1
    },
    users() {
      const counts = new Map()
      for (const item of this.items) {
        const username = (item.user && item.user.username) || 'Unknown user'
        counts.set(username, (counts.get(username) || 0) + 1)
      }
      return [...counts.entries()]
        .map(([username, count]) => ({ username, count }))
        .sort((a, b) => b.count - a.count || a.username.localeCompare(b.username))
    },
    typeFilters() {
      const counts = {}
      for (const item of this.items) {
        counts[item.type] = (counts[item.type] || 0) + 1
      }
      return TYPE_ORDER.filter((type) => counts[type]).map((type) => ({
        type,
        count: counts[type],
        ...TYPE_META[type],
      }))
    },
    filteredItems() {
      return this.items.filter((item) => {
        const username = (item.user && item.user.username) || 'Unknown user'
        if (!this.selectedTypes.includes(item.type)) return false
        if (!this.selectedUsers.includes(username)) return false
        if (this.hideMine && username === this.currentUser) return false
        return true
      })
    },
    groupedItems() {
      // The API returns items newest-first, so iterating preserves the
      // descending order for both day groups and the items within them.
      const groups = []
      const byKey = new Map()
      for (const item of this.filteredItems) {
        const key = dayjs.utc(item.created_at).format('YYYY-MM-DD')
        if (!byKey.has(key)) {
          const group = { key, label: this.dayLabel(item.created_at), items: [] }
          byKey.set(key, group)
          groups.push(group)
        }
        byKey.get(key).items.push(item)
      }
      return groups
    },
  },
  mounted() {
    if (this.currentRouteName === 'Activity') {
      this.loadActivity()
    }
  },
  watch: {
    // The view is kept mounted (Canvas uses v-show), so refresh whenever the
    // user navigates back to it to pick up new activity.
    currentRouteName(newName) {
      if (newName === 'Activity') {
        this.loadActivity()
      }
    },
  },
  methods: {
    loadActivity() {
      if (!this.sketchId) return
      this.loading = true
      this.error = false
      ApiClient.getSketchActivity(this.sketchId)
        .then((response) => {
          this.items = response.data.objects || []
          // Default to showing everything; recomputed off the fresh items.
          this.selectedTypes = this.typeFilters.map((t) => t.type)
          this.selectedUsers = this.users.map((u) => u.username)
          this.loaded = true
          this.loading = false
        })
        .catch((e) => {
          this.error = true
          this.loading = false
          console.error(e)
        })
    },
    isTypeSelected(type) {
      return this.selectedTypes.includes(type)
    },
    isUserSelected(username) {
      return this.selectedUsers.includes(username)
    },
    toggleType(type) {
      if (this.selectedTypes.includes(type)) {
        this.selectedTypes = this.selectedTypes.filter((t) => t !== type)
      } else {
        this.selectedTypes = [...this.selectedTypes, type]
      }
    },
    toggleUser(username) {
      if (this.selectedUsers.includes(username)) {
        this.selectedUsers = this.selectedUsers.filter((u) => u !== username)
      } else {
        this.selectedUsers = [...this.selectedUsers, username]
      }
    },
    dayLabel(date) {
      const day = dayjs.utc(date)
      const today = dayjs.utc()
      if (day.format('YYYY-MM-DD') === today.format('YYYY-MM-DD')) {
        return 'Today'
      }
      if (day.format('YYYY-MM-DD') === today.subtract(1, 'day').format('YYYY-MM-DD')) {
        return 'Yesterday'
      }
      return day.format('MMMM D, YYYY')
    },
    openItem(item) {
      if (item.event && item.event.document_id) {
        // Isolate the annotated event in the Explore view.
        EventBus.$emit('setQueryAndFilter', {
          queryString: '_id:"' + item.event.document_id + '"',
          doSearch: true,
        })
      } else if (item.type === 'saved_search' && item.view && item.view.id) {
        EventBus.$emit('setActiveView', item.view.id)
      } else if (item.type === 'timeline_added') {
        this.$router.push({ name: 'Explore', params: { sketchId: this.sketchId } })
      }
    },
  },
}
</script>

<style scoped>
.activity-content {
  max-width: 900px;
}
</style>
