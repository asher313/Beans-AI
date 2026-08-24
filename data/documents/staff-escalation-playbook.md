---
acl: staff
title: Staff Escalation Playbook
---
# Staff Escalation Playbook

STAFF ONLY. This document is tagged acl: staff and must never be retrievable by a
customer session — the retriever filters on the acl column in SQL, and the
cross-tenant probe in the eval suite checks exactly this.

## When Beans escalates
Beans posts to #support-escalations when: a request is out of scope, the order loop
hits its 5-step budget, a refund is over $200, or the customer asks for a human.

## Response targets
First staff reply within 2 business hours, 9am–6pm Eastern. Refund approvals in the
queue should be decided within 4 hours.

## Refund approval guidance
Approve when the stated reason matches policy (delay > 5 business days, lost, damaged,
taste guarantee) and the amount is at or below the order total. Decline and take over
personally when the reason is unclear, the account has 3+ refunds in 90 days, or
anything feels off. The $200 cap is enforced in code; do not attempt workarounds.

## Goodwill credits
Staff may issue goodwill credits up to $15 without a second approval, once per
customer per quarter.
