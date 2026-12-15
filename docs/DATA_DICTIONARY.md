# Data dictionary

## Source

Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D. Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Transactions of a UK-based online gift retailer from 1 December 2009 to 9 December 2011. Many of its
customers are wholesalers. The data is not committed to this repository, and no changes are made to
the source file. It contains **no stock levels**, so nothing here is a stockout label.

## Input columns

| Workbook | Documentation | Internal name | Notes |
|---|---|---|---|
| Invoice | InvoiceNo | `invoice_no` | Starts with C for cancellations, A for bad-debt adjustments |
| StockCode | StockCode | `stock_code` | Upper-cased: the source mixes `15056BL` and `15056bl` |
| Description | Description | `description` | Free text, and not always the same for one product |
| Quantity | Quantity | `quantity` | Negative for returns and corrections |
| InvoiceDate | InvoiceDate | `invoice_date` | Date and time |
| Price | UnitPrice | `unit_price` | Pounds sterling |
| Customer ID | CustomerID | `customer_id` | Missing for 22.8% of rows |
| Country | Country | `country` | Customer's country |

Text dates are read as ISO first and then day first (UK style).

## Row labels

Every row gets exactly one label. Checks run in the order shown and the first match wins. **No rows
are deleted**: the labelled file has as many rows as the source.

| Order | Label | Rows | % | Units | Treatment |
|---|---|---:|---:|---:|---|
| 1 | `duplicate` | 34,335 | 3.217 | 198,713 | Exact copy in every column. First occurrence kept |
| 2 | `missing_stock_code` | 0 | 0 | 0 | Demand cannot be attributed |
| 3 | `invalid_date` | 0 | 0 | 0 | Excluded |
| 4 | `invalid_quantity` | 0 | 0 | 0 | Missing, zero or not a number |
| 5 | `non_product` | 5,801 | 0.543 | 10,121 | Postage, fees, manual entries, vouchers, test codes |
| 6 | `cancellation` | 17,915 | 1.678 | −467,740 | C invoices. Counted as returns |
| 7 | `negative_adjustment` | 3,391 | 0.318 | −564,306 | Negative without a C invoice: damages, stock corrections |
| 8 | `invalid_price` | 2,572 | 0.241 | 243,643 | Positive quantity at zero or negative price: no purchase |
| 9 | `voided_sale` | 1,706 | 0.160 | 223,411 | Fully cancelled by the same customer in the same week |
| 10 | `sale` | 1,001,651 | 93.843 | 10,964,650 | **Counts as demand** |
| | **Total** | **1,067,371** | **100** | | |

Counts were produced by this project's pipeline on the full workbook.

### Findings behind these rules

- **The sheets overlap.** Both contain 1 to 9 December 2010. That explains 22,202 of the 34,335
  duplicates. The other 12,133 are repeats within a sheet. Some of those may be genuine repeated
  lines, but the data offers no way to tell.
- **The two largest orders were mistakes.** 80,995 units of product 23843 were cancelled 12 minutes
  later, and 74,215 units of 23166 after 16 minutes. Leaving them in would have distorted training.
- **One large cancelled order remains.** Customer 14277 ordered 87,167 units on 9 August 2010 and
  cancelled on 28 September. Removing it would use information from seven weeks in the future, so
  it stays in demand and appears as a return in September.
- **Rows without a customer ID are kept.** Demand is per product, so the customer is not needed.
- **Rows without a description are kept.** A product's most common description is shown instead.

## Derived fields

| Field | Definition |
|---|---|
| `week_start` | Monday of the week |
| `demand_units` | Sum of `sale` quantities. **The forecasting target** |
| `returned_units` | Cancelled units, excluding those that voided a same-week sale |
| `net_units` | `demand_units − returned_units` |
| `revenue` | Sum of quantity × unit price over `sale` rows |

Only complete Monday-to-Sunday weeks are modelled: 104 of them, starting 7 December 2009 to
28 November 2011. The last day in the file is a Friday, and a part-recorded week would look like a
collapse in demand.
