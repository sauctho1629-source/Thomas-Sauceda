# Logistic Regression Results

## 1. Model Purpose
This classifier was used as a linear baseline model for rotor diagnosis. It predicts:
- balance_state
- unbalance_type

using the same simplified balancing inputs used for the Random Forest model.

### Inputs used
- RPM
- Plane 1 amplitude
- Plane 1 phase
- Plane 2 amplitude
- Plane 2 phase
- Trial mass
- Trial angle
- Trial radius

---

## 2. Why Logistic Regression Was Chosen
Logistic Regression was selected as a comparison model because it is simpler and more interpretable than Random Forest. It provides a useful baseline for determining whether the rotor diagnosis problem can be separated with mostly linear decision boundaries.

---

## 3. Training Split
The same 80/20 split was used so the results could be compared fairly with the Random Forest classifier.

- 80% training
- 20% testing

Using the same split allowed a direct comparison between the two classifiers under identical conditions.

---

## 4. Backend Process
The backend process was the same as for the Random Forest model:

1. Synthetic rotor cases were generated in `data_generator.py`
2. Labels for balance state and unbalance type were assigned in `label_rules.py`
3. The dataset was saved to CSV
4. `train_model.py` loaded the data and performed an 80/20 split
5. Logistic Regression was trained on the same 8 balancing features
6. Accuracy, classification report, and confusion matrix were generated
7. The trained model was saved in `ml_data/models`

---

## 5. Classification Results

### Balance State Accuracy
- Accuracy: (put your Logistic Regression balance-state accuracy here)

### Unbalance Type Accuracy
- Accuracy: (put your Logistic Regression unbalance-type accuracy here)

---

## 6. Interpretation
Logistic Regression served as a useful baseline model, but because it is a linear classifier, it may not capture the more complex nonlinear relationships present in rotor vibration data.

If its performance was lower than Random Forest, that suggests the rotor diagnosis problem is not purely linear and benefits from more flexible classification models.

If it performed reasonably well for balance state but less well for unbalance type, this would make sense because balanced vs imbalanced may be easier to separate than the four different unbalance categories.

---

## 7. Comparison to Random Forest
Compared with Random Forest, Logistic Regression is:
- simpler
- easier to interpret
- faster to train

However, it may be less accurate for complex classes such as dynamic or quasi-static unbalance, where the decision boundaries are less clear.

This comparison is important because it shows how model complexity affects prediction quality.

---

## 8. Summary
The Logistic Regression model provided an interpretable baseline for rotor diagnosis. Its results help demonstrate whether a simple linear classifier is sufficient or whether a more flexible nonlinear method such as Random Forest is better suited for this application.