# Ticket Classification Report

- Text column: `ticket_text` | Target column: `category` | Rows: 900
- MultinomialNB weighted F1: 0.9501 (acc=0.9500)
- LogisticRegression weighted F1: 0.9613 (acc=0.9611)
- Champion saved to `models/ticket_clf.pkl`: `logreg`

## Classification Report (logreg)
```text
                       precision    recall  f1-score   support

       app_or_account       0.90      0.93      0.92        30
         food_quality       1.00      0.97      0.98        30
        late_delivery       0.93      0.93      0.93        30
      payment_failure       0.97      1.00      0.98        30
        refund_status       1.00      0.97      0.98        30
wrong_or_missing_item       0.97      0.97      0.97        30

             accuracy                           0.96       180
            macro avg       0.96      0.96      0.96       180
         weighted avg       0.96      0.96      0.96       180

```
