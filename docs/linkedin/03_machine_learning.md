# Machine-learning milestone

I improved my model's headline metric from 73% to 66% error. Then I threw that version away.

I was forecasting weekly sales for 2,642 retail products. Training the model to minimise absolute error
cut its WAPE nicely. It also made the forecasts about 30% too low.

The reason is that retail demand is skewed. If a product sells 0, 1, 1, 2 and 46 units, the "typical" week
is 1, but the average is 10. Absolute error rewards predicting 1. Order to that forecast and the shelf is
soon empty.

So I went back to a model that targets average demand.

On four weeks the models had not been trained on:
• Naive forecast: 72.1% WAPE
• 8-week moving average: 62.4%
• XGBoost: 58.3%

That is better than the simple average, but not by a huge margin, and I think that is worth saying.

Lesson: ask what a metric rewards before you celebrate it.

#MachineLearning #Forecasting #DataScience
