Classifier: # Support Vector Machine (SVM)
Kernel: Radial Basis Function (RBF)
Training Split: 60% training / 40% testing

## Balance State prediction 
Accuracy: 0.5092

The SVM model showed significantly lower performance when predicting the balance state compared to other classifiers. The confusion matrix indicates that the model predicted nearly all observations as imbalanced, failing to correctly classify balanced cases.

This behavior suggests that the SVM struggled to separate the two classes effectively in the feature space, likely due to:

Overlapping feature distributions between balanced and imbalanced cases
Sensitivity to feature scaling and parameter tuning
Lack of clear linear or separable boundaries in the dataset

## Unbalance Type Prediction 
Accuracy: 0.3508

The SVM model performed poorly in classifying unbalance types. The classification report shows that the model heavily favored predicting the quasi_static class while failing to correctly identify:

couple
dynamic
static

This is confirmed by the confusion matrix, where most predictions collapse into a single category.

## Interpretation of Results 
The poor performance of the SVM model indicates that it is not well-suited for this dataset without additional tuning. Specifically:

The RBF kernel, while powerful, requires careful parameter tuning (C and gamma) to perform effectively
The dataset likely contains non-uniform feature distributions that are not easily separated by SVM boundaries
Compared to Random Forest, SVM lacks robustness when handling:
mixed feature types (amplitude, phase, geometry)
nonlinear relationships without proper tuning

## Comparison with Other Models

Random Forest significantly outperformed SVM, achieving:
perfect accuracy (1.000) for balance state
strong performance (0.6767) for unbalance type
Logistic Regression performed well for balance state (0.9922) but struggled with unbalance type (0.3511)
SVM performed the worst overall, particularly for unbalance classification

## Conclusion

The Support Vector Machine model demonstrated limited effectiveness for this application. While SVM is a powerful classifier in many contexts, its performance here was constrained by:

lack of parameter tuning
complex, overlapping feature relationships
sensitivity to dataset structure

As a result, SVM is not recommended as the primary classifier for this rotor imbalance detection problem without further optimization.