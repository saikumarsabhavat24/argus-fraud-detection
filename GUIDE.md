# Reading Argus line by line

Start with the notebook, run training once, then follow one payment through the app. The numbers below match the source lines. Blank lines separate ideas. In Python, indentation groups statements, a dot accesses a method or attribute, and square brackets select items. A DataFrame is a table, a Series is a labeled column and a NumPy array holds values by position.

## notebooks/01_explore.ipynb

1. Path locates the project. sys.path lets the notebook import the same split function as training. Pandas reads the CSV, pyplot draws charts and IPython displays the saved PNG.
2. Move up one directory if running inside notebooks. Read the file, divide it by time and inspect training shape (rows, columns). Count missing cells and identical rows. Identical payments may be distinct events, so leave them in place.
3. Count each Class and sort by label so index 1 means fraud. Divide by training size. Multiply by 100 through the percent formatter.
4. Create two axes. Plot counts on a log scale so both bars are visible. Group amounts by label, draw boxes from the first to third quartile and color them to match. Save, close and display the image.
5. Divide legitimate count by training size to see the accuracy of ignoring all fraud.

## src/core.py

- 1–4. The opening string describes the module. NumPy is shortened to np. The comprehension constructs V1 through V28 because range stops before 29. Append Amount.
- 7–9. features receives a table. Copy only approved columns in a fixed order. Extra inputs including Class cannot become predictors.
- 10–11. Reject infinities, missing values and negative payments. The exception lets the app show a useful message.
- 12–13. pop removes and returns Amount from the copy. log1p computes ln(1 + amount), so zero maps to zero. Return 29 columns.
- 16–18. split finds two elapsed seconds from percentiles. These boundaries use timestamps only.
- 19–21. Return rows before the first boundary, between boundaries and at or after the second. The ampersand requires both middle conditions.
- 24–26. Subtract each legitimate training mean and divide by its standard deviation. A z value of 2 means two standard deviations above average.
- 27. Square to count both directions, sum across columns and halve. A single two-standard-deviation deviation contributes 2. For independent Gaussian features the omitted log-density terms are constant for every row.
- 30–31. Look up the trained trees in the saved dictionary. Ask for the margin, the score before turning it into a probability.
- 32. reshape makes one column with as many rows as needed. The fitted sigmoid computes 1 / (1 + exp(−(a × margin + b))). Select column 1, the fraud probability, for every row.
- 35–37. Multiply probability by the original euro amount for expected loss.
- 38–41. Stack the three cost formulas side by side. Index 0, 1 or 2 maps to the matching action name. Keeping this order consistent matters.
- 44–48. Import SHAP only when an explanation is requested. TreeExplainer uses the fitted tree structure. Its baseline plus all feature contributions reconstructs the raw margin.

The empty src/__init__.py marks this directory as a Python package.

## src/train.py

- 1–10. json writes readable results. Joblib saves fitted objects. Pandas and NumPy handle data. Scikit-learn provides metrics and the calibrator. Import the classifier and shared functions.
- 13–16. Define the workflow, read and sort the CSV, unpack the three periods and build training features.
- 17. Use 160 boosting rounds. Limit tree depth to four splits along a path. Scale updates by 0.08 to learn gradually.
- 18. hist groups values into bins for faster splits. Seed 42 controls randomness. Three worker threads limit CPU use.
- 19. Fit using training Class as the answer for each row. No other period trains the trees.
- 21–23. Predict untouched validation margins and fit one logistic regression slope and intercept to validation labels.
- 25. Select legitimate training rows and remove DataFrame labels for NumPy calculations.
- 26–27. axis=0 works down each column. A tiny lower bound prevents division by zero for constant features.
- 28. Store the score below which roughly 99% of legitimate training examples fall. Future flag rates can differ.
- 29–31. Package both estimators, the mean and spread vectors and the cutoff. Save them together to prevent mixing different runs.
- 33–35. Build test inputs xt, extract answers y separately and predict calibrated probabilities p.
- 36. A probability of at least one half counts as a positive for classification metrics.
- 37–38. Recover original amounts. argmin across each row returns the cheapest action index. Ties choose the first action.
- 40. Substitute observed labels for probabilities after decisions are fixed. Review still uses its assumed average catch rate.
- 41. Add the first cost column for an allow-everything baseline.
- 42. Pair each row number with its chosen column index and sum only those entries.
- 43–46. Compute anomaly scores. Start a results dictionary and record total rows and fraud counts for each period.
- 47. ROC-AUC measures ranking of fraud above legitimate payments, with half credit for ties.
- 48. Average precision summarizes precision as recall increases, using each recall increment as its weight.
- 49–51. Precision is 53/63, recall is 53/75 and F1 is their harmonic mean. Undefined precision defaults to zero.
- 52. Rows are true classes and columns are predictions. Convert the matrix to lists for JSON.
- 53–54. Compare mean squared differences between labels and probabilities before and after calibration. Lower is better.
- 55. Evaluate the anomaly ranking separately using the same labels.
- 56–57. enumerate pairs action numbers with names. Count matches and convert to ordinary integers.
- 58–61. Save baseline and policy totals. Divide their difference by test size and multiply by 1,000 for comparability.
- 62–64. Open the report for writing, indent JSON for readability and print the results.
- 67–68. Call train only when running this module directly. Importing it leaves saved files alone.

## app.py

- 1–7. Path checks files. Joblib restores the bundle. Pandas reads rows. Streamlit draws the interface. Import the scoring functions used in training.
- 9–12. Set the browser title and wide layout, show the replay context and locate the model.
- 13–16. Stop with a training command if the model is missing. Otherwise load the dictionary.
- 19–22. Cache the CSV to avoid parsing it on every click. Changing the file modification time refreshes this cache.
- 25–28. Find the CSV, read it and keep the same latest period as the test split.
- 29–30. The optional filter uses recorded labels for browsing only. This selection cannot estimate model performance.
- 31–32. Start counting examples at 1. Subtract one for Python indexing and use double brackets to keep a table.
- 33–36. Without the dataset, show a file picker and wait for input.
- 37–41. Read the first row only. Report a parsing problem and stop if needed.
- 43–45. Convert approved columns to numbers. Build features and retain the untransformed amount for costs.
- 46–48. A missing column, empty row or invalid number triggers a friendly message.
- 50–52. Take the first probability, the three costs for that row and its independent anomaly score.
- 53–56. Make three display columns. Show the cheapest action, percentage and payment size.
- 57–58. Pair each name with its cost using zip and join the formatted text.
- 59–61. Compare the Gaussian score to the saved cutoff and show a warning when exceeded.
- 63–65. Compute SHAP values and label each contribution with its feature name.
- 66–68. Rank by magnitude but plot original signed contributions. Only the eight largest appear.
- 69–70. Hide the raw row and any recorded outcome in an expandable section.

## tests/test_argus.py

- 1–8. Import test tools, the saved model reader, data libraries, Streamlit simulator and shared code.
- 11–15. Group small checks in a unittest class. Compare three probability inputs at €100 with the expected decisions. These are arithmetic checks, never training records.
- 17–18. Check the Gaussian formula against a known two-dimensional distance.
- 21–24. Skip integration checks if either required local file is absent.
- 25–29. Read data and verify time boundaries are strict and all rows are accounted for.
- 30–32. Compare three real feature rows with and without time and labels. They must match.
- 33–35. Reload the bundle and require all probabilities to lie between zero and one.
- 36–39. Compare the SHAP reconstruction with direct model margins, allowing small floating-point differences.
- 41–43. Run the Streamlit script with a generous initial timeout and check for exceptions.
- 44–46. Select fraud examples, rerun and verify that three metrics remain visible.
