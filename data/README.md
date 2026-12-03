# Data

`raw/default_of_credit_card_clients.csv` is the UCI *Default of Credit Card Clients* dataset
(30,000 rows, 24 attributes + target), converted from the original Excel file.

* Source: UCI Machine Learning Repository, dataset 350.
  https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
* Reference: Yeh, I-C., and Lien, C-H. (2009). The comparisons of data mining techniques for the predictive accuracy of
  probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480.
* Licence: Creative Commons Attribution 4.0 (CC BY 4.0).
* Checks: 30,000 rows and 6,636 defaults (22.12 %), the figures published with the dataset.
* SHA-256 of the CSV: `4edce6da569b2c30788a85fd98a9bafb1a983e8ca1a7aac875dd7ff853cbd0bb`.
* Provenance of this copy: the Excel file was read from a public GitHub repository that redistributes it; it was not downloaded from
  UCI in the environment where the project was built (network access was restricted). `scripts/download_data.py` downloads
  it from UCI and rebuilds the CSV; the checks above detect any difference in content.
