We must verify that the following features are implemented for all trees and methods:
* Prefix search for categorical variables, by ranking them p/q
* Best-first search
* max_leaves hyperparameters, and max_x_splits and max_y_splits, with None meaning no limit
* \lambda (p+\lambda)/(q + \lambda) regularization
* Efficiency histogram splits, avoiding searching splits for every row. Histogram's
edges must be positioned between observed values that define next and previous histograms
* Efficient validation loss verification for early stopping, avoiding recomputing the proba for each sample for every round.
* Row subsampling for boosting methods
* Col subsampling for boosting methods
