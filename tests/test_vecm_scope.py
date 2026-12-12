import ast
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import rolling_sigmmd as rs


class VecmScopeTests(unittest.TestCase):
    def test_loader_excludes_models_and_requires_model_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); date='20150105'
            path=root/f'formation_table/BIC_based_model_selection/2015/{date}_150min_nonStationary_lag5_pvalue95.csv'
            path.parent.mkdir(parents=True)
            rows=[dict(S1='1101',S2=str(1200+i),VECM_Model_Type=m,w1=.5,w2=-.5,
                Johansen_intercept=0,Johansen_slope=0,Johansen_std=.01,Del_min=16)
                for i,m in enumerate([1,2,3,4,5,0,3.5,'invalid'])]
            pd.DataFrame(rows).to_csv(path,index=False)
            good,excluded,reason=rs.formation_rows(root,date)
            self.assertIsNone(reason); self.assertEqual(good.vecm_model.tolist(),[1,2,3])
            self.assertEqual(sum(r['reason']=='excluded_vecm_model_4_5' for r in excluded),2)
            self.assertEqual(sum(r['reason']=='invalid_vecm_model' for r in excluded),3)
            pd.DataFrame(rows).drop(columns='VECM_Model_Type').to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError,'Missing formation columns'): rs.formation_rows(root,date)

    def test_model_exclusion_reason_survives_split_selection(self):
        candidates=pd.DataFrame([dict(date=d,pair_id='1101-1102') for d in ['20130102','20130103','20131101','20131102']])
        skips=pd.DataFrame([dict(date=d,pair_id='1101-1103',reason='excluded_vecm_model_4_5') for d in ['20130105','20131105','20140105']])
        _,_,actual=rs.select_fold(candidates,skips,rs.rolling_splits()[0])
        self.assertEqual(set(actual.reason),{'excluded_vecm_model_4_5'})
        self.assertEqual(set(actual.split),{'train','valid','test'})

    def test_formation_generator_filters_after_selection_and_clears_stale_output(self):
        # Execute the real top-level script on one synthetic day and one pair.
        # Only IO location/calendar and econometric dependencies are replaced.
        source=Path(rs.__file__).parent/'formation_generation/FormationTable.py'
        raw=pd.DataFrame({'1101':np.exp(np.linspace(3,3.1,271)), '1102':np.exp(np.linspace(4,4.1,271))})
        fake=types.ModuleType('MyTool')
        fake.Binal_comb=lambda ids:np.array([[0,1]])
        fake.order_select=lambda *args:1
        fake.new_mean_by_teacher_kao=lambda *args:(0.,0.)
        fake.Johansen_std_correct=lambda *args:1.
        parameter_calls=[]
        def params(*args):
            parameter_calls.append(args[1])
            return None,np.array([[.5],[-.5]]),None,None,None,None,None
        fake.JCItestpara_spilCt=params
        class Fit:
            def test_whiteness(self,**kwargs): return types.SimpleNamespace(pvalue=.9)
            def test_normality(self): return types.SimpleNamespace(pvalue=.9)
        fake_var=lambda *args:types.SimpleNamespace(fit=lambda *a:Fit())
        for model in [1,2,3,4,5]:
            with tempfile.TemporaryDirectory() as tmp:
                tree=ast.parse(source.read_text(encoding='utf8'))
                replacements={'years':['2016'],'months':['01'],'days':['04'],'output_root':tmp}
                for node in tree.body:
                    if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                        key=node.targets[0].id
                        if key in replacements: node.value=ast.parse(repr(replacements[key]),mode='eval').body
                ast.fix_missing_locations(tree)
                fake.JCI_AutoSelection=lambda *args,m=model:m
                target=Path(tmp)/'2016/20160104_150min_nonStationary_lag5_pvalue95.csv'
                target.parent.mkdir(); pd.DataFrame({'VECM_Model_Type':[5]}).to_csv(target,index=False)
                parameter_calls.clear()
                with patch.dict(sys.modules,{'MyTool':fake}),patch('pandas.read_csv',return_value=raw.copy()),patch('statsmodels.tsa.api.VAR',side_effect=fake_var),contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(tree,str(source),'exec'),{'__file__':str(source),'__name__':'__main__'})
                output=pd.read_csv(target)
                self.assertIn('S1',output.columns)
                self.assertEqual(output.VECM_Model_Type.tolist(),[model] if model<=3 else [])
                self.assertEqual(parameter_calls,[model] if model<=3 else [])


if __name__=='__main__': unittest.main()
