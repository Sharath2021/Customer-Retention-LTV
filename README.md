# Customer Retention and Lifetime Value

An interactive app that shows how well an online retailer keeps its customers, how much revenue its best customers bring in, and who is likely to buy again in the next 90 days.

**Data:** UCI Online Retail (public), about 542K transaction records from a UK online gift retailer, December 2010 to December 2011.

## Run it

    pip install -r requirements.txt
    streamlit run app.py

## Rebuild the data file

    python prepare_data.py online-retail-dataset.csv

## Main findings

- About 20% of new customers order again the month after their first order.
- The top 20% of customers bring in about 74% of revenue.
- In the 30% of customers the model ranks highest, 85% bought again within 90 days, against 57% overall.
- For predicting future revenue, ranking by past spend works about as well as the model.

## Limits

One year of data from one retailer, many of whose customers are wholesalers. The test period (September to December) is peak season. Value is revenue, not profit.
