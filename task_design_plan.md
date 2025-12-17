# WebAgent Task Design Plan

This document defines a practical, reusable scheme for designing WebArena-style tasks. It is aligned with the goals of Go-Browse, SynthAgent, and WebTraverse: diverse, executable, and verifiable tasks with controlled difficulty and coverage across websites.

## Scope
- Target websites: shopping, shopping_admin, reddit, gitlab, map.
- Primary goal: produce tasks that are feasible, verifiable, and varied.
- Output format: JSONL tasks (one task per line) plus optional summary reports.

## Task Schema (JSONL)
Required fields:
- site: string or array of strings (for cross-site tasks)
- role: string (user persona)
- intent: string (high-level intent)
- difficulty: "L1" | "L2" | "L3" | "L4" | "L5"
- cross_site: boolean
- task: string (natural language instruction)
- constraints: array of strings
- entities: array of strings (concrete entities or placeholders)
- success_criteria: string (verifiable completion)
- notes: string (optional)

## Difficulty Levels
- L1: single-step action or single-page info lookup.
- L2: multi-step within same site (search -> filter -> open -> confirm).
- L3: multi-constraint or aggregation (sort + filter + compare/calc).
- L4: multi-entity workflow within a site (create + configure + review).
- L5: cross-site workflow (collect -> transfer -> publish or report).

## Cross-Site Task Matrix (Allowed)
- reddit -> gitlab: collect links or content and write to repo.
- gitlab -> reddit: promote repo, post announcement with repo details.
- shopping -> reddit: summarize reviews or product info and post.
- map -> reddit: route or POI findings posted to a forum.
- map -> shopping: route/POI info used to make a purchase decision.

## Intent Taxonomy (by Site and Role)
### shopping (buyer)
- Discover/Compare: browse, search, filter, sort, compare.
- Purchase: add to cart, checkout, reorder, modify address.
- Post-purchase: review, refund, order status, return request.
- Budget/Analytics: spend summaries by period/category.

### shopping_admin (merchant/operator)
- Catalog: create product, edit description, disable product.
- Inventory: update stock, mark out of stock, receive shipment.
- Pricing/Promotion: price rules, discounts, sales.
- Review/Support: approve reviews, respond to complaints.
- Analytics: reports, top products, search terms.

### reddit (user/moderator)
- Consume: search, open threads, subscribe, upvote/downvote.
- Contribute: post, comment, ask question, create forum.
- Moderation: update sidebar, manage settings.

### gitlab (developer/pm)
- Repo lifecycle: create repo, apply template, set license.
- Issue/MR flow: create issue, assign, review, comment.
- Collaboration: invite members, set status, follow accounts.
- Analytics: commits, top contributors, activity summaries.

### map (traveler)
- Navigation: route, travel time, compare modes.
- POI discovery: nearby places, shortest walk, coordinates.
- Multi-stop: optimal routing across several locations.

## Task Design Rules
- Must be executable using real UI actions supported by the site.
- Prefer verifiable outputs (numbers, names, order ids, post titles).
- Avoid ambiguous phrasing (e.g., "find something nice").
- Respect site constraints and avoid external web access.
- For cross-site tasks, define explicit source -> target flow.

## Recommended Task Mix (per batch)
- L1: 25%
- L2: 35%
- L3: 25%
- L4: 10%
- L5: 5%
Cross-site tasks should be sparse and explicit.

## Task Generation Prompt (English)
```
You are a WebArena task generator. Produce tasks based on the given
site(s) and role. Follow these rules:
1) Tasks must be feasible on the target site(s).
2) Each task must include clear, verifiable goals and constraints.
3) Avoid vague goals and unsupported site features.
4) Assign a difficulty level L1-L5 and cross_site true/false.
5) Output JSONL with fields:
   site, role, intent, difficulty, cross_site, task,
   constraints, entities, success_criteria, notes.
Generate tasks with this mix: L1 25%, L2 35%, L3 25%, L4 10%, L5 5%.
Use cross-site only for allowed pairs.
```

## Task Summary/QA Prompt (English)
```
You are a task set reviewer. Given JSONL tasks, provide:
1) Distribution by site/role/intent/difficulty/cross_site.
2) Duplicate or near-duplicate tasks (point out similarity).
3) Feasibility risks (missing preconditions, unclear goals, unsupported UI).
4) Coverage gaps (missing intent types or difficulty tiers).
5) Ten new task directions (only directions, not full tasks).
Return Markdown with clear section titles.
```

## Optional Template Cleanup for intent_templates.json
- Normalize slots (order_id, repo, subreddit, product, etc).
- Merge duplicates and unify phrasing.
- Fix typos and grammar.
- Tag each template with site and intent for controlled sampling.
