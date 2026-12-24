from data_utils import *
from features import *
from models import *
d,f,s=load_epl_dataset()
print(len(d),f,s,flush=True)
assert len(d)==3800
x,t,h=build_feature_dataset(d)
a=train_and_evaluate(x)
print(pd.DataFrame(a['metrics']).T,pd.DataFrame(a['score_metrics']).T,sep='\n')
print(predict_match(a,get_snapshot_features(t,h,'Arsenal','Liverpool'))['predicted_score'])
print(a['weights'])
assert a["n_train"] == 3230 and a["n_test"] == 570
assert len(FEATURE_COLUMNS)==28
prior, teams, history = build_feature_dataset(d.iloc[:-1])
last = d.iloc[-1]
snapshot = get_snapshot_features(teams, history, last.HomeTeam, last.AwayTeam)
np.testing.assert_allclose([snapshot[k] for k in FEATURE_COLUMNS],
                           x.iloc[-1][FEATURE_COLUMNS].astype(float), equal_nan=True)
for home, away in [('Arsenal','Liverpool'), ('Chelsea','Fulham'), ('Everton','Man City')]:
    result = predict_match(a, get_snapshot_features(t,h,home,away))
    assert np.isclose(sum(result["win_probability"].values()),1)
    u,v = result["predicted_score"]
    assert result["decision"] == ("H" if u>v else "A" if u<v else "D")
print("OK")
