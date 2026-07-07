# Live API test — gst.jaypokale.me

Endpoint: `POST /query/stream` (SSE). Model: self-hosted vLLM `Qwen/Qwen3.6-27B-FP8`.
Progress: **5/50** answered. `cache` = replayed from semantic cache (instant); `web`/`internet` = live official/open-web fetch; `general` = LLM fallback (often an honest abstain).

| # | Route | Conf | Time | Cites | Question |
|---|-------|------|------|-------|----------|
| 1 | cache | 0.776 | 1.7s | 2 | What are the blocked credits under Section 17(5) of the CGST Act? |
| 2 | cache | 0.77 | 0.7s | 4 | Can I claim input tax credit on a motor vehicle used for business? |
| 3 | cache | 0.75 | 0.7s | 5 | What are the conditions to claim input tax credit under Section 16? |
| 4 | provision | None | 183.7s | 0 | What is the time limit to claim input tax credit on an invoice? |
| 5 | provision | None | 181.9s | 0 | Is input tax credit available on works contract services? |

---

## Q1. What are the blocked credits under Section 17(5) of the CGST Act?

`route=cache` · `conf=0.776` · `1.7s`

Section 17(5) of the CGST Act, 2017, enumerates specific goods and services for which input tax credit is blocked, meaning it cannot be claimed by a registered person. Based on the provided context, the blocked credits include:

* **Motor vehicles:** Vehicles for the transportation of persons with an approved seating capacity of not more than thirteen persons (including the driver), except when used for further supply of such vehicles, transportation of passengers, or imparting driving training [1].
* **Vessels and aircraft:** Except when used for specific permitted purposes (details of which are truncated in the source) [1].
* **Membership:** Membership of a club, health, and fitness centre [2].
* **Travel benefits:** Travel benefits extended to employees on vacation, such as leave or home travel concession [2].

Note that credit for these items becomes available if they are used for making an outward taxable supply of the same category or as an element of a taxable composite or mixed supply [2].

**Citations:**
- [1] Acts — Section 17 · 22 Jul 2017 · #1 — acts.pdf
- [2] Acts — Section 17 · 22 Jul 2017 · #2 — acts.pdf

> Informational only, not legal advice. Verify against the cited primary source.

---

## Q2. Can I claim input tax credit on a motor vehicle used for business?

`route=cache` · `conf=0.77` · `0.7s`

Generally, no; input tax credit on motor vehicles with an approved seating capacity of not more than thirteen persons (including the driver) is blocked under Section 17(5)(a) [1]. However, you can claim credit if the vehicle is used for further supply of such vehicles, transportation of passengers, or imparting driving training [1]. Credit is also available for insurance, servicing, repair, and maintenance services related to these vehicles if they are used for the specified taxable purposes or if you are engaged in manufacturing such vehicles or supplying general insurance services for them [2][3]. If the vehicle is used partly for business and partly for other purposes, the credit is restricted to the portion attributable to business [4].

**Citations:**
- [1] Acts — Section 17 · 22 Jul 2017 · #1 — acts.pdf
- [2] Acts — Section 17 · 22 Jul 2017 · #2 — acts.pdf
- [3] Acts — Section 17 · 22 Jul 2017 · #3 — acts.pdf
- [4] Acts — Section 17 · 22 Jul 2017 · #4 — acts.pdf

> Informational only, not legal advice. Verify against the cited primary source.

---

## Q3. What are the conditions to claim input tax credit under Section 16?

`route=cache` · `conf=0.75` · `0.7s`

To claim input tax credit under Section 16 of the CGST Act, a registered person must satisfy specific documentary, physical, and procedural conditions outlined in Section 16(2) [1]. The mandatory conditions are:

* Possession of a tax invoice or debit note issued by a registered supplier, or other prescribed tax-paying documents [2].
* The supplier must have furnished the details of the invoice or debit note in their statement of outward supplies, and these details must be communicated to the recipient as specified under Section 37 [2].
* The details of input tax credit communicated to the registered person under Section 38 must not have been restricted [3].
* The registered person must have received the goods or services [4]. For goods, this includes cases where delivery is made to a recipient or another person on the direction of the registered person (whether acting as an agent or otherwise) before or during movement, either by transfer of documents of title or otherwise [3]. For services, this includes cases where services are provided to any person on the direction of and on account of the registered person [3].
* The tax charged on the supply must have been actually paid to the Government, either in cash or through the utilization of input tax credit admissible for that supply, subject to the provisions of Section 41 [5].
* The registered person must have furnished the return under Section 39 [5].

Practically, this means you cannot claim credit merely by holding an invoice; you must verify that the supplier has uploaded the invoice to the portal (GSTR-1), that the credit is visible in your GSTR-2B/2A without restriction, and that you have physically received the supply before filing your GSTR-3B.

**Citations:**
- [1] Section 16(1) — Entitlement to Input Tax Credit · 22 Jul 2017 — acts.pdf
- [2] Acts — Section 16 · 22 Jul 2017 · #2 — acts.pdf
- [3] Acts — Section 16 · 22 Jul 2017 · #3 — acts.pdf
- [4] Acts — Section 16 · 22 Jul 2017 · #4 — acts.pdf
- [5] Acts — Section 16 · 22 Jul 2017 · #5 — acts.pdf

> Informational only, not legal advice. Verify against the cited primary source.

---

## Q4. What is the time limit to claim input tax credit on an invoice?

`route=provision` · `conf=None` · `183.7s` · **ERROR: wall-clock timeout >180s (server queued/stalled)**

_(no text)_

---

## Q5. Is input tax credit available on works contract services?

`route=provision` · `conf=None` · `181.9s` · **ERROR: wall-clock timeout >180s (server queued/stalled)**

_(no text)_

---
