# Research log

Official sources only. Each row says what was checked, what the source states, and how far it was
verified. "Excerpt" means the claim was read from a search result of the official domain; the primary
document was not opened. Anything marked excerpt must be re-read in full before it drives a decision.
Checked 2026-12-23. Issue: #120.

| Topic                  | Source                                                                                       | What it states                                                                                                                                                                                                          | Verified             |
| ---------------------- | -------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- |
| RBI payment aggregator | RBI, Regulation of Payment Aggregators Directions, 2025 (rbi.org.in master directions index) | Net worth Rs 15 crore at application, Rs 25 crore by end of third financial year after authorisation, held on an ongoing basis. Replaces the 2021 figures (Rs 5 crore, then Rs 15 crore).                               | Excerpt, dates mixed |
| NPCI UPI collect       | NPCI UPI consolidated circular (npci.org.in)                                                 | Collect is not permitted on P2P transactions. No 2026 circular found that withdraws collect for P2M. The PayU claim in the design review stays unverified.                                                              | Excerpt              |
| NPCI UPI MDR           | NPCI FAQ, MDR on select UPI P2M transactions (updated 2026-10-15)                            | MDR on select P2M transactions to start after Diwali on a date to be notified. Small-merchant tier stays at zero MDR. Not needed by a sandbox simulator; recorded for fee-model realism.                                | Excerpt              |
| Passwords              | NIST SP 800-63B-4, final (pages.nist.gov/800-63-4/sp800-63b.html)                            | Single-factor password minimum 15 characters, 8 if used only inside MFA. Verifiers should allow at least 64 characters. No composition rules. Count Unicode code points. The 2024 draft said 8, so cite the final text. | Excerpt              |
| Card data scope        | PCI SSC, SAQ A v4.0.1 and FAQ 1588 (pcisecuritystandards.org)                                | SAQ A needs all card functions outsourced and all payment-page elements from a compliant provider. A redirect page still keeps the merchant site in scope. Scripts criterion applies to embedded pages.                 | Excerpt              |
| Webhooks               | Razorpay docs, Validate and Test Webhooks (razorpay.com/docs/webhooks/validate-test)         | HMAC-SHA256 over the raw body with the webhook secret, header `X-Razorpay-Signature`. Verify the raw bytes, not re-serialised JSON. Old secret stays valid while old retries drain.                                     | Excerpt              |
| Razorpay test UPI      | Razorpay docs, checkout test page                                                            | Test VPAs `success@razorpay`, `failure@razorpay`, `pending@razorpay`. One page says UPI Intent and QR need Live mode, which conflicts with the no-real-money rule.                                                      | Excerpt              |

## Effect on decisions

- Sandbox only, no PA claim: the PA net-worth floor makes real operation impossible at zero cost (ADR 0001).
- Password rule moves to NIST final: 15 minimum, 64 maximum accepted, no composition rules (feeds #51).
- Webhook verification uses raw-body HMAC with constant-time compare (feeds #75).
- No card data path: hosted checkout only, redirect page still treated as in scope (feeds #69).
- UPI collect: do not model P2P collect; P2M collect status stays an open question (feeds #61, #79).

## Still unverified

- Primary RBI direction text and any amendment after 2025-09-15.
- Whether NPCI withdrew P2M collect. Needs the NPCI circulars page.
- Razorpay webhook retry timing (blog only, not reference docs).
- Dataset licences for PaySim and IEEE-CIS (from the 12-17 design review).
