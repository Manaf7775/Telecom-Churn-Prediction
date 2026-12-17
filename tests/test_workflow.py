import unittest
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from src import workflow as w

class TestWorkflow(unittest.TestCase):
    def test_synthetic_cleaning_and_encoding(self):
        raw = pd.DataFrame({'customerID':['a','b','c','d'], 'Unnamed: 0':[0,1,2,3],
            'SeniorCitizen':[0,1,0,1], 'tenure':[0,2,5,8], 'MonthlyCharges':[30,50,80,40],
            'TotalCharges':[' ', '100','400','320'], 'Contract':['Monthly','Annual','Monthly','Annual'],
            'Churn':['No','Yes','Yes','No']})
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'data.csv'; raw.to_csv(path,index=False)
            X,y,a=w.load_data(path)
            self.assertEqual(a['zero_tenure_filled'],1)
            self.assertEqual(X.loc[0,'TotalCharges'],0)
            self.assertNotIn('customerID',X.columns)
            self.assertNotIn('Churn',X.columns)
            self.assertEqual(y.tolist(),[0,1,1,0])
            prep=w.preprocessor(X).fit(X)
            novel=X.iloc[[0]].copy(); novel['Contract']='Unknown'
            self.assertTrue(np.isfinite(prep.transform(novel)).all())
    @unittest.skipUnless(w.DATA.exists(),'Course CSV is local only')
    def test_course_data_split(self):
        X,y,a=w.load_data(); tr,te,yr,ye=w.split_data(X,y)
        self.assertEqual((a['rows'],a['features'],a['churned']),(5986,19,1587))
        self.assertEqual((len(yr),len(ye)),(4788,1198))
        self.assertFalse(set(tr.index)&set(te.index))
        self.assertLess(abs(yr.mean()-ye.mean()),.005)
        self.assertEqual(a['remaining_missing'],0)
    def test_model_pipeline(self):
        X=pd.DataFrame({'tenure':[0,1,2,3,4,5], 'MonthlyCharges':[10,20,30,40,50,60],
            'TotalCharges':[0,20,60,120,200,300], 'Contract':['a','b','a','b','a','b']})
        y=pd.Series([0,1,0,1,0,1])
        for model in w.candidates(X).values():
            probs=model.fit(X,y).predict_proba(X)
            self.assertEqual(probs.shape,(6,2)); np.testing.assert_allclose(probs.sum(axis=1),1)
if __name__=='__main__': unittest.main()
