# Report draft: concepts assigned to Member B

Draft text for the report. The definitions do not depend on results, so they can be written now; the bracketed notes mark where findings go later.

## Pooled model

A pooled model is a single model fitted to the observations of all 17 assets stacked together, instead of one model per asset. Every row is treated as a draw from the same relationship between features and future volatility, so the model has one set of coefficients (or one set of trees) for every asset.

Pooling trades specificity for data. A per-asset model can fit that asset's own behavior, but sees only about 50,000 minutes. A pooled model sees about 800,000 and can estimate shared effects more precisely, such as how strongly recent volatility persists. This helps most for assets with little history; COIN, for example, starts trading only in April. The cost is that a plain pooled model cannot tell assets apart. If two assets have different typical volatility levels, the model must predict from raw feature values alone, and it will be biased for assets whose levels sit far from the average.

[Results: compare per-asset and pooled error by asset; note which assets gain and which lose.]

## Asset-specific normalized features

A feature is normalized per asset when each value is expressed relative to that asset's own typical level instead of in raw units. We use the z-score: subtract the asset's mean of the feature and divide by the asset's standard deviation, both computed from the training period of each fold only.

Raw features are not comparable across assets. A one-minute volume of 100,000 shares is quiet for TSLA and extreme for TGP, and a realized volatility that is ordinary for NIO is unusually high for UBS. After normalization, a value of +1 means "one standard deviation above this asset's own norm" for every asset, so a pooled model can learn one rule that transfers.

Normalization removes differences in level, which the model then needs back in order to forecast volatility in absolute terms. Asset identifiers supply this. In the linear models they are one-hot encoded: 17 columns, one per asset, each equal to 1 on that asset's rows and 0 elsewhere. Each identifier's coefficient acts as an asset-specific intercept. The third training setup therefore shares the slopes across assets while letting the baseline level differ.

Computing the statistics from training data only matters. Using validation-period values would let information from the future enter the features.

[Results: with D, compare identifiers only, normalization only, and both.]

## Ridge and Lasso (method section)

Both models fit a linear regression of y = log(RV + eps) on the features, with a penalty on coefficient size added to the squared-error loss. Ridge penalizes the sum of squared coefficients and shrinks all of them toward zero without removing any. Lasso penalizes the sum of absolute coefficients and sets some exactly to zero, so it also selects features.

The penalty matters here because the features are strongly correlated: realized volatility over 5, 15 and 30 minutes overlap, and the high-low range measures nearly the same thing. Without a penalty, correlated features can take large offsetting coefficients that fit noise.

The penalty strength alpha is chosen separately in each fold. The last 20% of training days are held out, a grid of alpha values is fitted on the rest, and the value with the lowest held-out RMSE is used to refit on all training rows. Features are standardized with training-period statistics before fitting, so the penalty treats all features alike and coefficient sizes can be compared.

[Results: regularization path, chosen alpha per fold, which features Lasso keeps, coefficient signs.]
