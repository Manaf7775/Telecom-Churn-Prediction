"""Reference workflow for telecom churn: audit, EDA, train, evaluate, explain.

Run from the repository root with ``python -m src.workflow``. All fitted
transformations live inside scikit-learn Pipelines to prevent data leakage.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay,
    RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/raw/Project2_dataset.csv'
FIG = ROOT / 'artifacts/figures'
MET = ROOT / 'artifacts/metrics'
MOD = ROOT / 'artifacts/models'
SEED = 42
NUM = ['tenure', 'MonthlyCharges', 'TotalCharges']
DROP = ['customerID', 'Unnamed: 0']
SCORING = {'accuracy':'accuracy', 'precision':'precision', 'recall':'recall',
           'f1':'f1', 'roc_auc':'roc_auc', 'average_precision':'average_precision'}
# Colors consistently distinguish the positive (churn) class and retention.
BLUE, ORANGE, GRAY = '#245b85', '#c46b35', '#84929f'


def setup():
    for folder in (FIG, MET, MOD):
        folder.mkdir(parents=True, exist_ok=True)


def write_json(name, data):
    (MET / name).write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def load_data(path=DATA):
    """Validate the provided snapshot and make deterministic type corrections.

    No fitted statistics or target-dependent transformations are applied here.
    Missing total charges are set to zero only when tenure is zero, a domain
    assumption explicitly documented in the report. Other missing values are
    handled by training-fold imputation.
    """
    raw = pd.read_csv(path)
    if raw.customerID.duplicated().any():
        raise ValueError('Duplicate customer IDs: revisit customer-level splitting.')
    if set(raw.Churn.unique()) != {'Yes', 'No'}:
        raise ValueError('Unexpected target labels.')
    df = raw.drop(columns=DROP).copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    bad = df.TotalCharges.isna()
    zero = bad & df.tenure.eq(0)
    df.loc[zero, 'TotalCharges'] = 0.0
    # Treat a binary indicator as categorical rather than a continuous amount.
    df['SeniorCitizen'] = df['SeniorCitizen'].astype(str)
    y = df.pop('Churn').map({'No':0,'Yes':1}).astype(int)
    audit = {'rows':len(raw), 'raw_columns':len(raw.columns), 'features':df.shape[1],
             'retained':int((y==0).sum()), 'churned':int(y.sum()), 'churn_rate':float(y.mean()),
             'duplicate_ids':int(raw.customerID.duplicated().sum()),
             'invalid_total_charges':int(bad.sum()), 'zero_tenure_filled':int(zero.sum()),
             'remaining_missing':int(df.isna().sum().sum())}
    return df, y, audit


def split_data(X, y):
    """Freeze the 20% holdout before exploring feature-target relationships."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=145, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def eda(X_train, y_train, audit):
    """Compute full-dataset counts and training-only exploratory statistics."""
    setup(); write_json('data_audit.json', audit)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.bar(['Retained', 'Churned'], [audit['retained'], audit['churned']], color=[BLUE, ORANGE])
    ax.bar_label(bars, padding=4); ax.set_ylim(0, 5000); ax.set_ylabel('Customers')
    ax.set_title('Target distribution (all records)')
    save_plot(fig, 'target_distribution.png')
    train = X_train.assign(Churn=y_train)
    factors = ['Contract', 'InternetService', 'PaymentMethod', 'TechSupport', 'OnlineSecurity', 'SeniorCitizen']
    groups = []
    for field in factors:
        g = train.groupby(field, dropna=False)['Churn'].agg(['size','sum','mean']).reset_index()
        g.columns = ['category','customers','churned','churn_rate']; g.insert(0,'feature',field)
        groups.append(g)
    rates = pd.concat(groups, ignore_index=True)
    rates.to_csv(MET / 'training_churn_rates.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 3.1))
    g = rates[rates.feature.eq('Contract')].sort_values('churn_rate')
    bars = ax.barh(g.category, 100*g.churn_rate, color=BLUE)
    ax.bar_label(bars, fmt='%.1f%%', padding=4); ax.set_xlim(0, 55)
    ax.set_xlabel('Observed churn rate (%)'); ax.set_title('Contract type | training set')
    save_plot(fig, 'contract_churn.png')
    fig, axs = plt.subplots(1,2,figsize=(8,3.2))
    for ax, col, unit in zip(axs, ['tenure','MonthlyCharges'], ['Months','Dataset currency units']):
        ax.boxplot([train.loc[train.Churn.eq(c),col] for c in (0,1)], tick_labels=['Stay','Churn'], showfliers=False)
        ax.set_title(col); ax.set_ylabel(unit)
    save_plot(fig, 'numeric_distributions.png')
    summary = train.groupby('Churn')[NUM].median()
    summary.to_csv(MET / 'training_numeric_medians.csv')
    return rates, summary


def preprocessor(X_train):
    """Column-wise imputation, scaling and one-hot encoding, fitted only in pipeline."""
    cats = [c for c in X_train if c not in NUM]
    return ColumnTransformer([
        ('num', Pipeline([('impute',SimpleImputer(strategy='median')), ('scale',StandardScaler())]), NUM),
        ('cat', Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                         ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]), cats)
    ])


def candidates(X_train):
    classifiers = {
        'Majority baseline': DummyClassifier(strategy='most_frequent'),
        'Logistic regression': LogisticRegression(max_iter=2000, random_state=SEED),
        'Random forest': RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=SEED,n_jobs=2)
    }
    return {name: Pipeline([('preprocess',preprocessor(X_train)),('classifier',model)])
            for name,model in classifiers.items()}


def train(X_train, y_train):
    """Compare fixed candidate settings using 5-fold stratified CV; choose by AP."""
    setup()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    pipelines = candidates(X_train)
    rows = []
    for name, pipe in pipelines.items():
        # Suppress undefined-precision warning for a majority-only baseline by
        # using an explicit zero_division scorer; zero predicted positives means zero precision here.
        from sklearn.metrics import make_scorer
        scores = cross_validate(pipe, X_train, y_train, cv=cv,
            scoring={**SCORING, 'precision':make_scorer(precision_score,zero_division=0)}, n_jobs=1,
            error_score='raise')
        row={'model':name}
        for metric in SCORING:
            vals = scores['test_'+metric]
            row[metric+'_mean'] = float(vals.mean()); row[metric+'_std'] = float(vals.std())
        rows.append(row)
    results = pd.DataFrame(rows).sort_values('average_precision_mean',ascending=False).reset_index(drop=True)
    results.to_csv(MET / 'cv_results.csv',index=False)
    winner = results.loc[0,'model']
    fitted = pipelines[winner].fit(X_train,y_train)
    joblib.dump(fitted,MOD / 'selected_pipeline.joblib')
    write_json('selection.json',{'selected_model':winner,'selection_metric':'average_precision','threshold':0.5,
                               'seed':SEED,'cv_folds':5,'training_rows':len(y_train)})
    fig,ax=plt.subplots(figsize=(7,3.4))
    p=results.sort_values('average_precision_mean')
    bars=ax.barh(p.model,p.average_precision_mean,xerr=p.average_precision_std,color=[GRAY,BLUE,BLUE])
    ax.bar_label(bars,fmt='%.3f',padding=9); ax.set_xlim(0,1); ax.set_xlabel('Mean average precision (± fold SD)')
    ax.set_title('Model comparison | 5-fold training CV')
    save_plot(fig,'cv_comparison.png')
    return results, fitted, winner


def evaluate(model, name, X_test, y_test):
    """Evaluate the selected model once on the held-out test data at threshold 0.5."""
    setup()
    prob=model.predict_proba(X_test)[:,1]; pred=(prob>=0.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel()
    result={'model':name,'test_rows':len(y_test),'threshold':0.5,'prevalence':float(y_test.mean()),
        'accuracy':accuracy_score(y_test,pred),'precision':precision_score(y_test,pred,zero_division=0),
        'recall':recall_score(y_test,pred,zero_division=0),'f1':f1_score(y_test,pred,zero_division=0),
        'roc_auc':roc_auc_score(y_test,prob),'average_precision':average_precision_score(y_test,prob),
        'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
    write_json('test_metrics.json',result)
    fig,ax=plt.subplots(figsize=(4.5,3.6))
    ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=['Stay','Churn'],cmap='Blues',colorbar=False,ax=ax)
    ax.set_title('Held-out confusion matrix'); save_plot(fig,'confusion_matrix.png')
    fig,axs=plt.subplots(1,2,figsize=(8.5,3.6))
    RocCurveDisplay.from_predictions(y_test,prob,ax=axs[0],name=name); axs[0].plot([0,1],[0,1],'--',color=GRAY)
    axs[0].set_title('ROC curve')
    PrecisionRecallDisplay.from_predictions(y_test,prob,ax=axs[1],name=name)
    axs[1].axhline(y_test.mean(),ls='--',color=GRAY,label='Prevalence'); axs[1].legend(fontsize=8); axs[1].set_title('Precision–recall curve')
    save_plot(fig,'test_curves.png')
    return result


def explain(model,X_test,y_test):
    """Measure held-out AP loss when each original feature is shuffled.

    This is predictive association, not causal effect; correlated variables may
    share or mask their contribution. Do not tune the model on these results.
    """
    setup()
    p=permutation_importance(model,X_test,y_test,scoring='average_precision',n_repeats=12,random_state=SEED,n_jobs=1)
    out=pd.DataFrame({'feature':X_test.columns,'mean_ap_drop':p.importances_mean,'std_ap_drop':p.importances_std}).sort_values('mean_ap_drop',ascending=False)
    out.to_csv(MET/'permutation_importance.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4.0)); top=out.head(8).sort_values('mean_ap_drop')
    ax.barh(top.feature,top.mean_ap_drop,xerr=top.std_ap_drop,color=BLUE)
    ax.axvline(0,color=GRAY,lw=1); ax.set_xlabel('Decrease in average precision after shuffling')
    ax.set_title('Original-feature permutation importance | test set')
    save_plot(fig,'feature_importance.png')
    return out


def main():
    X,y,audit=load_data(); Xt,Xv,yt,yv=split_data(X,y)
    eda(Xt,yt,audit); cv,model,name=train(Xt,yt)
    result=evaluate(model,name,Xv,yv); importance=explain(model,Xv,yv)
    print(cv[['model','average_precision_mean','roc_auc_mean','f1_mean']].to_string(index=False))
    print(json.dumps(result,indent=2)); print(importance.head(8).to_string(index=False))

if __name__=='__main__':
    main()
