
## Part C1: Requirements
### Hardware Specifications
* Tested Environment: AMD Ryzen 5 2600X @ 3.60 GHz, 16 GB DDR4 RAM
* Estimated Minimum Requirements: Dual-Core x64 CPU @ 2.0 GHz, 8 GB RAM, 2 GB free disk space

### Software Specifications
* Operating System: Microsoft Windows 11
* IDE: JestBrains PyCharm Pro
* Interpreter: Python 3.11

### Core Dependencies and Libraries (requirements.txt)
* `pandas>=2.0.0` — Data ingestion, cleaning, and manipulation
* `numpy>=1.24.0` — Numerical operations and array transformations
* `scikit-learn>=1.3.0` — Machine learning algorithms, data scaling, cross-validation, and metrics
* `joblib>=1.3.0` — Model serialization and artifact saving
* `matplotlib>=3.7.0` — Confusion matrix rendering and metric plot generation

## Part C2: Instructions
* Step 1: Ensure that Python 3.11 is set as the interpreter for the virtual environment
* Step 2: Open IDE terminal and install the needed dependencies and libraries from requirements.txt
   * pip install -r requirements.txt
* Step 3: Navigate to src/data_preprocessing.py and run the file
  * This completes Part B1 by ingesting the raw data, cleaning missing values, dropping unneeded columns, removing encounter identifiers, encoding categorical ICD-9, and outputting the preprocessed CSV file used to train the models
* Step 4: Navigate to src/model_training.py and run the file
  * This completes Parts B2-B4 by splitting the preprocessed data into an 80/20 train/test split, builds and trains the three models, calculates evaluation metrics, and outputs artifacts
* Step 5: Navigate to src/model_optimization.py and run the file (This one took my computer the longest to run ~2 minutes)
  * This completes Parts B5 and B6 by performing a 5-fold Stratified Cross-Validation on the training set, optimizing using RandomizedSearchCV, and GridSearchCV
  * Here I also added the Top 10 Most Influential Features and ROC Curve comparison chart 
* Step 6: Explore the outputs folder to view the generated charts and outputs
  * 'evaluation_metric.txt' for Part B4 summary
  * 'optimized_results.txt' for Part B5-B6 summary
    * Notice the Recall score of 0.6129 indicates that the model caught 61.29% of early readmissions before they left the hospital!
    

<strong> **DO NOT DISTRIBUTE OR PUBLICLY POST SOLUTIONS TO THESE LABS. MAKE ALL FORKS OF THIS REPOSITORY WITH SOLUTION CODE PRIVATE. PLEASE REFER TO THE STUDENT CODE OF CONDUCT AND ETHICAL EXPECTATIONS FOR COLLEGE OF INFORMATION TECHNOLOGY STUDENTS FOR SPECIFICS. ** </strong>

# WESTERN GOVERNORS UNIVERSITY

## D683 – ADVANCED AI AND ML

Welcome to Advanced AI and ML!

For specific task instructions and requirements for this assessment, please refer to the course page.