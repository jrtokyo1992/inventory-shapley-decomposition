import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from policy_simulation_engine import PolicySettings, rolling_backtest, one_window, demo_demand

# All-zero demand: no orders, no stockouts; initial stock unchanged
x=np.zeros(100)
cfg=PolicySettings(model='Moving average',context_window=3,initial_train_periods=30,test_horizon=20,initial_inventory=5,lead_time=2,review_interval=4)
s,t=rolling_backtest(x,cfg)
assert len(s)==3
assert t.order_placed.sum()==0
assert (t.ending_inventory==5).all()
assert (s.stockout_rate==0).all()

# Constant demand after burn-in: q expected = target - projected.
# At run t=30, initial=100, demand 10, L=2, I=4, alpha=.25.
# projected end t+L = 90-20 = 70; target = 50; q=0.
# t=34, onhand=50 (after 5 periods' consumption), projected=30, target=50 => q=20.
x=np.full(150,10.)
cfg=PolicySettings(model='Moving average',context_window=4,initial_train_periods=30,test_horizon=30,initial_inventory=100,lead_time=2,review_interval=4,safety_coefficient=.25)
s,t=rolling_backtest(x,cfg)
first=t[t.run==1].set_index('relative_period')
assert first.loc[0,'order_placed']==0,first.loc[0,'order_placed']
assert first.loc[4,'order_placed']==20,first.loc[4,'order_placed']
assert first.loc[4,'future_order_arrival']==7
assert first.loc[7,'receipts']==20
assert all(t.ending_inventory>=0)
assert np.isclose(s.iloc[0]['loss'],.6*s.iloc[0]['stockout_rate']+.4*s.iloc[0]['normalized_inventory'])

# Model smoke tests on synthetic demand
for model in ('Ridge','Random forest','Gradient boosting','MLP'):
    s,t=rolling_backtest(demo_demand(110).demand,PolicySettings(model=model,context_window=7,initial_train_periods=70,test_horizon=40,lead_time=2,review_interval=4))
    assert len(s)==1
    assert np.isfinite(s.loss).all()
    assert (t.order_placed>=0).all()
    assert (t.lost_demand>=0).all()
    print(model,round(s.iloc[0].loss,4))
print('ALL TESTS PASSED')

# New: window count and choice of chronological subset.
series=demo_demand(200).demand.to_numpy()
config=PolicySettings(model='Moving average',context_window=5,initial_train_periods=60,
                      test_horizon=20,max_windows=3,window_selection='Most recent')
s,t=rolling_backtest(series,config)
assert len(s)==3 and s.test_start.tolist()==[140,160,180]
assert np.isfinite(s[['train_rmse','test_rmse','train_mae','test_mae','train_bias','test_bias']]).all().all()
assert (s.train_wape>=0).all() and (s.test_wape>=0).all()
config=PolicySettings(model='Moving average',context_window=5,initial_train_periods=60,
                      test_horizon=20,max_windows=2,window_selection='Earliest')
s,t=rolling_backtest(series,config)
assert s.test_start.tolist()==[60,80]
assert set(['one_step_forecast','demand']).issubset(t.columns)

# No lookahead: the first test forecast must come from preceding training observations.
const=np.full(100,10.)
cfg=PolicySettings(model='Moving average',context_window=4,initial_train_periods=30,
                   test_horizon=20, initial_inventory=500)
s,t=rolling_backtest(const,cfg)
assert np.allclose(t.one_step_forecast,10.)
assert np.allclose(s.train_rmse,0.) and np.allclose(s.test_rmse,0.)
print('ADDITIONAL V4 TESTS PASSED')
