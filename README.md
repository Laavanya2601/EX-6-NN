<H3>ENTER YOUR NAME: LAAVANYA R</H3>
<H3>ENTER YOUR REGISTER NO: 212224230135</H3>
<H3>EX. NO.6</H3>
<H3>DATE: 03/12/2026</H3>
<H1 ALIGN =CENTER>Heart Thyroid Disease using MLP</H1>
<H3>Aim:</H3>  To construct a  Multi-Layer Perceptron to predict heart attack using Python
<H3>Algorithm:</H3>

step 1. Import the required Python libraries such as NumPy, Pandas, Matplotlib and Scikit-learn.

step 2. Load the Thyroid Disease dataset from the CSV file.

step 3. Display the dataset shape, columns and first few records.

step 4. Remove duplicate records and handle missing values.

step 5. Separate the input features (X) and target variable (Y).

step 6. Convert categorical data into numerical values using encoding techniques.

step 7. Split the dataset into training and testing sets using an 80:20 ratio.

step 8. Normalize the input features using StandardScaler.

step 9. Initialize the MLPClassifier with hidden layers (100, 50), ReLU activation and Adam optimizer.

step 10. Train the MLP model using the training dataset.

step 11. Predict thyroid disease classes using the testing dataset.

step 12. Calculate the model accuracy using accuracy_score.

step 13. Generate the confusion matrix and classification report.

step 14. Plot the training loss convergence graph.

step 15. Display the final prediction results and performance metrics.

<H3>Program: </H3>

```
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

dataset = pd.read_csv("full_dataset.csv")

features = dataset.iloc[:, :-1].values
target = dataset.iloc[:, -1].values

features[:, 18:] = np.log1p(np.maximum(features[:, 18:], 0))

x_train, x_test, y_train, y_test = train_test_split(
    features,
    target,
    test_size=0.20,
    random_state=42
)

standard_scaler = StandardScaler()
x_train = standard_scaler.fit_transform(x_train)
x_test = standard_scaler.transform(x_test)

model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    alpha=1,
    max_iter=1000,
    random_state=42
)

model.fit(x_train, y_train)

loss_values = model.loss_curve_

predicted_output = model.predict(x_test)

acc = accuracy_score(y_test, predicted_output)
print(f"Accuracy: {acc*100:.2f} %")

plt.figure(figsize=(8, 5))
plt.plot(loss_values)
plt.title("MLP Training Loss Convergence")
plt.xlabel("Iteration")
plt.ylabel("Training Loss")
plt.show()

cm = confusion_matrix(y_test, predicted_output)
cr = classification_report(y_test, predicted_output)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(cr)
```

<H3>Output:</H3>


<img width="935" height="855" alt="image" src="https://github.com/user-attachments/assets/a88175e2-87f3-496a-a57e-fbf4810a59c3" />


<H3>Results:</H3>
Thus, an ANN with MLP is constructed and trained to predict the Thyroid Diseaseusing python.
