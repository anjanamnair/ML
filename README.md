# Introduction to Machine Learning: coursework

Group coursework (Group 5) for *Introduction to Machine Learning* at Bauhaus-Universität Weimar.

The programming exercises predict **argument quality and clarity scores** from tabular text features. Each exercise implements a model family in Python, mostly from first principles with NumPy and Pandas, then writes predictions for a held-out test set.

## Contents

| Folder | Topic | Main file |
| --- | --- | --- |
| [`Project2`](Project2) | Machine learning basics and linear regression for clarity scores | `ml2file (1).ipynb` |
| [`Project3`](Project3) | Logistic regression for argument quality, with data cleaning | `PFile/programming_exercise_logistic_model.py` |
| [`project4`](project4) | Neural network for argument quality | `programming_exercise_neural_networks.py` |
| [`Project5`](Project5) | CART decision trees for argument quality | `programming_exercise_decision_trees.py` |

Each folder also contains the training and test feature files (`.tsv`), the predictions we submitted and our written solutions (PDF).

## Running an exercise

```bash
pip install pandas numpy matplotlib pytest
cd Project5
python programming_exercise_decision_trees.py
```

The scripts expect the `.tsv` files in the same folder.

## Tools

Python · NumPy · Pandas · Matplotlib · Jupyter
