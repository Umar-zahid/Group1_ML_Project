import io
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from google.colab import files

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay,
                             classification_report, balanced_accuracy_score)
from sklearn.inspection import permutation_importance
import sklearn, sys

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style='whitegrid')
print('Python:', sys.version.split()[0], '| pandas:', pd.__version__, '| scikit-learn:', sklearn.__version__)

uploaded = files.upload()                                                        
if len(uploaded) != 1:
    raise ValueError('Please upload exactly one dataset file (ZIP or CSV).')
file_name, file_bytes = next(iter(uploaded.items()))

def get_full_csv(name, data):
    if name.lower().endswith('.csv'):
        if name.split('/')[-1] != 'bank-full.csv':
            raise ValueError('Please upload bank-full.csv, not the smaller sample CSV.')
        return data
    if not name.lower().endswith('.zip'):
        raise ValueError('Only ZIP and CSV files are supported.')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        matches = [x for x in names if x.split('/')[-1] == 'bank-full.csv']
        if matches:
            return archive.read(matches[0])
        nested = [x for x in names if x.split('/')[-1] == 'bank.zip']
        if nested:
            return get_full_csv('bank.zip', archive.read(nested[0]))
    raise ValueError('bank-full.csv was not found inside the uploaded ZIP.')

df = pd.read_csv(io.BytesIO(get_full_csv(file_name, file_bytes)), sep=';')
assert 'y' in df.columns, 'Target y is missing.'
assert len(df) >= 10000 and len(df.columns) - 1 >= 10, 'Dataset does not meet size requirements.'
print('Loaded manually:', file_name)
print('Shape:', df.shape)
display(df.head())

print('Data types:')
print(df.dtypes)
print('Missing values (NaN):')
display(df.isna().sum().to_frame('missing_count'))
print('Duplicate rows:', df.duplicated().sum())
print('Target distribution:')
display(df['y'].value_counts(dropna=False).to_frame('count'))
print('Numeric summary:')
display(df.describe().T)
print('Categorical summary:')
display(df.describe(include='object').T)
print('Unknown categorical values:')
display((df.select_dtypes('object') == 'unknown').sum().to_frame('unknown_count'))

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
sns.countplot(data=df, x='y', ax=axes[0,0]); axes[0,0].set_title('Term deposit subscription')
sns.histplot(df['age'], bins=30, ax=axes[0,1]); axes[0,1].set_title('Customer age')
sns.boxplot(data=df, x='y', y='balance', showfliers=False, ax=axes[1,0]); axes[1,0].set_title('Balance by subscription (outliers hidden for readability)')
job_rates = df.groupby('job')['y'].apply(lambda s: (s=='yes').mean()).sort_values()
job_rates.plot.barh(ax=axes[1,1]); axes[1,1].set_title('Subscription rate by job'); axes[1,1].set_xlabel('Proportion yes')
plt.tight_layout(); plt.show()
print('Positive class percentage:', round((df['y']=='yes').mean()*100, 2))
print('Interpretation: A majority-class baseline can have high accuracy when classes are imbalanced; compare F1, PR-AUC and recall too.')

numeric_cols_eda = df.select_dtypes(include='number').columns.tolist()
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.heatmap(df[numeric_cols_eda].corr(), cmap='coolwarm', center=0, ax=axes[0]); axes[0].set_title('Numeric feature correlations')
sns.boxplot(data=df, x='y', y='campaign', showfliers=False, ax=axes[1]); axes[1].set_title('Contacts during campaign vs target')
plt.tight_layout(); plt.show()
print('Outlier counts using IQR rule (descriptive only; no rows removed automatically):')
for col in numeric_cols_eda:
    q1, q3 = df[col].quantile([.25, .75]); iqr = q3-q1
    count = ((df[col] < q1-1.5*iqr) | (df[col] > q3+1.5*iqr)).sum()
    print(f'{col}: {count}')
print('Note: Large balances and campaign counts can be real values; automatic deletion could remove useful observations.')

data = df.drop_duplicates().copy()
print('Removed exact duplicates:', len(df)-len(data))
X = data.drop(columns=['y', 'duration'])
y = data['y'].map({'no':0, 'yes':1})
if y.isna().any():
    raise ValueError('Unexpected target values')
num_features = X.select_dtypes(include='number').columns.tolist()
cat_features = X.select_dtypes(exclude='number').columns.tolist()
print('Predictor count after leakage removal:', X.shape[1])
print('Numeric:', num_features)
print('Categorical:', cat_features)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y)
print('Training:', X_train.shape, 'Testing:', X_test.shape)
print('Training positive rate:', round(y_train.mean(),4), 'Testing positive rate:', round(y_test.mean(),4))

try:
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
except TypeError:
    encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)

preprocessor = ColumnTransformer([
    ('numeric', Pipeline([('imputer', SimpleImputer(strategy='median')),
                          ('scaler', StandardScaler())]), num_features),
    ('categorical', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                              ('encoder', encoder)]), cat_features)
])
models = {
    'Dummy Baseline': DummyClassifier(strategy='most_frequent'),
    'Logistic Regression': LogisticRegression(max_iter=1500, random_state=RANDOM_STATE),
    'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE),
    'Random Forest': RandomForestClassifier(n_estimators=120, max_depth=15, n_jobs=-1, random_state=RANDOM_STATE),
    'KNN': KNeighborsClassifier(n_neighbors=11),
    'Naive Bayes': GaussianNB()
}
pipelines = {name: Pipeline([('prep', preprocessor), ('model', model)]) for name, model in models.items()}
print('Five ML models + a separate majority-class baseline:', list(pipelines))

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
results = []
trained = {}
for name, pipe in pipelines.items():
    print('Training:', name)
    cv_scores = cross_validate(pipe, X_train, y_train, cv=cv,
                               scoring={'f1':'f1', 'roc_auc':'roc_auc'}, n_jobs=1)
    pipe.fit(X_train, y_train)
    trained[name] = pipe
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    results.append({
        'Model':name, 'CV F1':cv_scores['test_f1'].mean(),
        'CV ROC-AUC':cv_scores['test_roc_auc'].mean(),
        'Accuracy':accuracy_score(y_test,pred),
        'Balanced Accuracy':balanced_accuracy_score(y_test,pred),
        'Precision':precision_score(y_test,pred,zero_division=0),
        'Recall':recall_score(y_test,pred,zero_division=0),
        'F1':f1_score(y_test,pred,zero_division=0),
        'ROC-AUC':roc_auc_score(y_test,prob),
        'PR-AUC':average_precision_score(y_test,prob)
    })
result_df = pd.DataFrame(results).sort_values('F1',ascending=False)
display(result_df.round(4))

tuning = {
    'Logistic Regression': {'model__C':[0.01,0.1,1,10], 'model__class_weight':[None,'balanced']},
    'Random Forest': {'model__n_estimators':[80,120], 'model__max_depth':[8,15,None],
                      'model__min_samples_leaf':[1,3], 'model__class_weight':[None,'balanced']}
}
tuned = {}
for name, params in tuning.items():
    print('Tuning:',name)
    search = RandomizedSearchCV(pipelines[name], param_distributions=params, n_iter=6,
                                scoring='f1', cv=cv, random_state=RANDOM_STATE,
                                n_jobs=1, refit=True)
    search.fit(X_train, y_train)
    tuned[name] = search
    print('Best CV F1:',round(search.best_score_,4), 'Best params:',search.best_params_)
print('Tuning complete.')

tuned_rows=[]
for name, search in tuned.items():
    model=search.best_estimator_
    pred=model.predict(X_test)
    prob=model.predict_proba(X_test)[:,1]
    tuned_rows.append({'Model':name+' (tuned)', 'CV F1':search.best_score_,
                       'Accuracy':accuracy_score(y_test,pred),
                       'Precision':precision_score(y_test,pred,zero_division=0),
                       'Recall':recall_score(y_test,pred,zero_division=0),
                       'F1':f1_score(y_test,pred,zero_division=0),
                       'ROC-AUC':roc_auc_score(y_test,prob),
                       'PR-AUC':average_precision_score(y_test,prob)})
display(pd.DataFrame(tuned_rows).round(4))
                                                                
candidates = {**{k:(v, float(result_df.set_index('Model').loc[k,'CV F1'])) for k,v in trained.items() if k!='Dummy Baseline'},
              **{k+' (tuned)':(v.best_estimator_,v.best_score_) for k,v in tuned.items()}}
best_name = max(candidates, key=lambda k: candidates[k][1])
best_model = candidates[best_name][0]
print('Selected by training CV F1:',best_name)
print(classification_report(y_test,best_model.predict(X_test),target_names=['no','yes'],zero_division=0))

plot_df=result_df.set_index('Model')
fig, axes=plt.subplots(1,2,figsize=(15,5))
plot_df[['Precision','Recall','F1']].plot.bar(ax=axes[0],ylim=(0,1),rot=35); axes[0].set_title('Model comparison')
plot_df[['ROC-AUC','PR-AUC']].plot.bar(ax=axes[1],ylim=(0,1),rot=35); axes[1].set_title('Ranking performance')
plt.tight_layout();plt.show()
fig, axes=plt.subplots(1,3,figsize=(18,5))
ConfusionMatrixDisplay.from_estimator(best_model,X_test,y_test,display_labels=['no','yes'],ax=axes[0],cmap='Blues')
for name,model in trained.items():
    RocCurveDisplay.from_estimator(model,X_test,y_test,ax=axes[1],name=name)
    PrecisionRecallDisplay.from_estimator(model,X_test,y_test,ax=axes[2],name=name)
axes[0].set_title('Selected model confusion matrix')
axes[1].set_title('ROC curves');axes[2].set_title('Precision–Recall curves')
plt.tight_layout();plt.show()

importance = permutation_importance(best_model,X_test,y_test,scoring='f1',
                                    n_repeats=3,random_state=RANDOM_STATE,n_jobs=1)
imp_df = pd.DataFrame({'Feature':X_test.columns,'Mean F1 decrease':importance.importances_mean,
                       'Std':importance.importances_std}).sort_values('Mean F1 decrease',ascending=False)
display(imp_df)
plt.figure(figsize=(9,6))
sns.barplot(data=imp_df.head(12),x='Mean F1 decrease',y='Feature')
plt.title('Top feature importance (test-set permutation)');plt.tight_layout();plt.show()

baseline_f1 = float(result_df.set_index('Model').loc['Dummy Baseline', 'F1'])
best_pred = best_model.predict(X_test)
best_f1 = f1_score(y_test, best_pred, zero_division=0)
print('Selected model:', best_name)
print('Selected F1:', round(best_f1, 4))
print('Baseline F1:', round(baseline_f1, 4))
print('Top features:', ', '.join(imp_df.head(5)['Feature'].tolist()))

result_df.to_csv('bank_model_comparison.csv', index=False)
imp_df.to_csv('bank_feature_importance.csv', index=False)
print('Result CSV files saved.')
