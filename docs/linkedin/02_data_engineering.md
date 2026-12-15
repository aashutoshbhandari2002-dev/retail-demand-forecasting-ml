# Data engineering milestone

The biggest "sale" in my dataset never really happened.

A customer ordered 80,995 paper decorations. Twelve minutes later, the order was cancelled.

Leave it in, and a forecasting model learns from demand that never existed. But removing cancelled orders
has a trap of its own. Another order, for 87,167 units, was cancelled seven weeks later. A forecast made
in the meantime could not have known that.

So my rule is to remove a sale only if it was cancelled in the same week. Anything later stays in. Less
tidy, but honest.

Two other things I found in 1,067,371 rows:
• 34,335 duplicates, about two thirds of them because two workbook sheets overlap by nine days
• 22.8% of rows with no customer ID, which is fine when forecasting products

I label every row and delete none, so the totals always add up.

#DataEngineering #DataQuality #Pandas
