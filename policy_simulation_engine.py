"""Out-of-sample, single-item periodic-review inventory policy backtesting.

Convention: At end of period t, after realized demand and inventory accounting,
order q_t. It arrives at the START of period t+L+1. Order review at t % I == 0.
All model training targets come exclusively from observations strictly prior to each
backtest's test_start. During the test window, observed fulfilled SALES become new
lag features, to avoid using unavailable uncensored demand as model inputs.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

MODEL_OPTIONS = ("Moving average", "Ridge", "Random forest", "Gradient boosting", "MLP")

@dataclass(frozen=True)
class PolicySettings:
    lead_time: int = 2
    review_interval: int = 4
    safety_coefficient: float = 0.20
    context_window: int = 8
    initial_inventory: float = 100.
    model: str = "Ridge"
    test_horizon: int = 60
    initial_train_periods: int = 200
    seed: int = 42
    stockout_weight: float = .6
    max_windows: int | None = None
    window_selection: str = "Most recent"
    initial_pipeline: tuple = ()   # (relative_receipt_period, qty), optional


def validate_series(series):
    y = np.asarray(series, dtype=float)
    if y.ndim != 1 or len(y) < 10 or not np.all(np.isfinite(y)) or np.any(y < 0):
        raise ValueError("Demand must be a nonnegative, finite time series with at least 10 observations.")
    return y


class DemandForecaster:
    def __init__(self, model, window, seed=42):
        if model not in MODEL_OPTIONS:
            raise ValueError(f"Unknown forecasting model: {model}")
        self.model_name, self.window, self.seed = model, int(window), seed
        self.fitted = None

    def fit(self, history):
        a = np.asarray(history, float)
        if len(a) < self.window + 2:
            raise ValueError("Not enough training data relative to context window.")
        self.fallback = float(a.mean())
        if self.model_name == "Moving average":
            return self
        from sklearn.linear_model import Ridge
        from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
        from sklearn.neural_network import MLPRegressor
        X = np.array([a[i-self.window:i] for i in range(self.window,len(a))])
        y = a[self.window:]
        if self.model_name == "Ridge":
            self.fitted = Ridge(alpha=10.0)
        elif self.model_name == "Random forest":
            self.fitted = RandomForestRegressor(n_estimators=80, min_samples_leaf=3, max_features=.8, random_state=self.seed, n_jobs=1)
        elif self.model_name == "Gradient boosting":
            self.fitted = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=5, random_state=self.seed)
        elif self.model_name == "MLP":
            self.scale = max(1.,float(np.mean(a)))
            X=X/self.scale; y=y/self.scale
            self.fitted = MLPRegressor(hidden_layer_sizes=(32,16), max_iter=400, early_stopping=len(X)>=35, random_state=self.seed)
        self.fitted.fit(X,y)
        return self

    def training_predictions(self, history):
        """In-sample one-step fitted values with actual W past training observations.

        Descriptive fit diagnostic only, not leakage-free validation.
        """
        a=np.asarray(history,float)
        W=self.window
        if len(a)<W+2:
            raise ValueError("Not enough observations for training accuracy")
        X=np.array([a[i-W:i] for i in range(W,len(a))])
        if self.model_name=="Moving average":
            return X.mean(axis=1)
        if self.model_name=="MLP":
            pred=np.asarray(self.fitted.predict(X/self.scale),float)*self.scale
        else:
            pred=np.asarray(self.fitted.predict(X),float)
        return np.maximum(0.,pred)

    def predict_next(self, history):
        h=np.asarray(history[-self.window:],float)
        if len(h)!=self.window:
            raise ValueError("Forecast history shorter than context window")
        if self.model_name == "Moving average":
            return float(h.mean())
        if self.model_name == "MLP":
            value=float(self.fitted.predict((h/self.scale)[None,:])[0])*self.scale
        else:
            value=float(self.fitted.predict(h[None,:])[0])
        return max(0.,value)

    def forecast(self, history, steps):
        """Recursive one-step predictions; no true future observations are passed."""
        buf=list(np.asarray(history,float))
        preds=[]
        for _ in range(int(steps)):
            p=self.predict_next(buf)
            preds.append(p)
            buf.append(p)
        return np.asarray(preds,float)


def accuracy_metrics(actual, predicted, prefix):
    """Point forecast diagnostics. WAPE uses total actual demand as denominator."""
    actual=np.asarray(actual,dtype=float)
    predicted=np.asarray(predicted,dtype=float)
    valid=np.isfinite(actual)&np.isfinite(predicted)
    actual=actual[valid];predicted=predicted[valid]
    if len(actual)==0:
        return {f"{prefix}_rmse":np.nan, f"{prefix}_mae":np.nan,
                f"{prefix}_wape":np.nan, f"{prefix}_bias":np.nan}
    err=predicted-actual
    return {f"{prefix}_rmse":float(np.sqrt(np.mean(err**2))),
            f"{prefix}_mae":float(np.mean(np.abs(err))),
            f"{prefix}_wape":float(np.sum(np.abs(err))/np.sum(actual)) if np.sum(actual)>0 else np.nan,
            f"{prefix}_bias":float(np.mean(err))}


def one_window(demand, test_start, test_end, settings, fitted=None, run_id=1):
    y=validate_series(demand)
    W,L,I=settings.context_window,settings.lead_time,settings.review_interval
    if test_start < max(W+2, 1) or test_end > len(y) or test_end <= test_start:
        raise ValueError("Invalid backtest window")
    if fitted is None:
        fitted=DemandForecaster(settings.model,W,settings.seed+run_id).fit(y[:test_start])
    on_hand=float(settings.initial_inventory)
    if on_hand<0: raise ValueError("Initial inventory must be nonnegative")
    # Input pipeline arrival indices are relative to test-window start.
    pipeline={}
    for relative_date, qty in settings.initial_pipeline:
        if int(relative_date)<0 or float(qty)<0: raise ValueError("Invalid initial pipeline")
        pipeline[int(relative_date)]=pipeline.get(int(relative_date),0.)+float(qty)
    # Before test_start: actual demand is observable, and inventory never existed in this simulation.
    # Within test: append fulfilled sales, not hidden unmet demand, to available history.
    lag_history=list(y[:test_start])
    train_truth=y[W:test_start]
    train_fitted=fitted.training_predictions(y[:test_start])
    records=[]
    for t in range(test_start,test_end):
        rel=t-test_start
        # Genuine one-step-ahead forecast before observing this period's demand.
        # Test-time lags contain previous fulfilled sales, not unseen true demand.
        one_step_forecast=float(fitted.predict_next(lag_history))
        opening=on_hand
        receipt=pipeline.pop(rel,0.)
        available=opening+receipt
        d=float(y[t])
        sold=min(available,d)
        missed=d-sold
        on_hand=max(0.,available-d)
        lag_history.append(sold)
        is_review=(rel % I == 0)
        q=0.
        future_pred=np.full(L+I, np.nan)
        projected_end=np.nan; target=np.nan
        if is_review:
            future_pred=fitted.forecast(lag_history,L+I)
            # Future arrivals from previously placed orders through END of t+L;
            # new order arrives at START of t+L+1, and is excluded from this projection.
            existing_arrivals=sum(float(v) for arrival,v in pipeline.items() if rel < arrival <= rel+L)
            projected_end=on_hand+existing_arrivals-float(future_pred[:L].sum())
            target=float(future_pred[L:L+I].sum())*(1+settings.safety_coefficient)
            q=float(max(0,np.ceil(target-projected_end)))
            arrival_rel=rel+L+1
            pipeline[arrival_rel]=pipeline.get(arrival_rel,0.)+q
        records.append({'run':run_id,'period':t,'relative_period':rel,
                        'opening_inventory':opening,'receipts':receipt,'demand':d,
                        'one_step_forecast':one_step_forecast,
                        'fulfilled_sales':sold,'lost_demand':missed,'ending_inventory':on_hand,
                        'stockout':int(missed>1e-9),'order_placed':q,
                        'order_epoch':int(is_review),'predicted_inventory_before_receipt':projected_end,
                        'target_inventory':target,
                        'forecast_next_period':float(future_pred[0]) if is_review else np.nan,
                        'future_order_arrival':rel+L+1 if is_review else np.nan})
    trajectory=pd.DataFrame.from_records(records)
    avg_d=float(trajectory.demand.mean())
    stockout=float(trajectory.stockout.mean())
    avg_inv=float(trajectory.ending_inventory.mean())
    normalized=avg_inv / max(avg_d,1e-8)
    fill=1-float(trajectory.lost_demand.sum())/max(float(trajectory.demand.sum()),1e-8)
    loss=settings.stockout_weight*stockout+(1-settings.stockout_weight)*normalized
    summary={'run':run_id,'train_end':test_start-1,'test_start':test_start,
             'test_end':test_end-1,'train_size':test_start,'test_size':test_end-test_start,
             'stockout_rate':stockout,'fill_rate':fill,'avg_inventory':avg_inv,
             'avg_demand':avg_d,'normalized_inventory':normalized,'loss':loss,
             'total_orders':float(trajectory.order_placed.sum()),
             'lost_units':float(trajectory.lost_demand.sum())}
    summary.update(accuracy_metrics(train_truth,train_fitted,"train"))
    summary.update(accuracy_metrics(trajectory.demand,trajectory.one_step_forecast,"test"))
    return summary,trajectory


def rolling_backtest(demand, settings, progress=None):
    y=validate_series(demand)
    if settings.model not in MODEL_OPTIONS: raise ValueError("Invalid forecasting model")
    if settings.context_window < 1 or settings.lead_time < 0 or settings.review_interval < 1:
        raise ValueError("Context window and review interval must be positive; lead time must be nonnegative")
    if settings.safety_coefficient < 0 or settings.initial_train_periods < settings.context_window+2:
        raise ValueError("Check safety coefficient and training length")
    if settings.test_horizon < 1 or settings.stockout_weight<0 or settings.stockout_weight>1:
        raise ValueError("Check test horizon and stockout weight")
    if settings.initial_train_periods >= len(y):
        raise ValueError("Training period must leave test observations")
    starts=list(range(settings.initial_train_periods,len(y),settings.test_horizon))
    starts=[s for s in starts if len(y)-s>=settings.test_horizon]
    if settings.max_windows is not None:
        if settings.max_windows < 1 or int(settings.max_windows) != settings.max_windows:
            raise ValueError("Number of windows must be a positive integer")
        if settings.window_selection not in ("Most recent", "Earliest"):
            raise ValueError("Choose Most recent or Earliest windows")
        if settings.window_selection=="Most recent":
            starts=starts[-int(settings.max_windows):]
        else:
            starts=starts[:int(settings.max_windows)]
    if not starts:
        raise ValueError("Not enough observations for one complete test window")
    summaries=[]; trajectories=[]
    for i,start in enumerate(starts,1):
        end=start+settings.test_horizon
        fit=DemandForecaster(settings.model, settings.context_window,settings.seed+i).fit(y[:start])
        summary,traj=one_window(y,start,end,settings,fitted=fit,run_id=i)
        summaries.append(summary);trajectories.append(traj)
        if progress is not None: progress(i,len(starts))
    return pd.DataFrame(summaries),pd.concat(trajectories,ignore_index=True)


def demo_demand(periods=480, seed=2026):
    rng=np.random.default_rng(seed)
    t=np.arange(periods)
    mean=19+4*np.sin(t*2*np.pi/7)+2.5*np.sin(t*2*np.pi/46)+.008*t
    return pd.DataFrame({'period':t,'demand':rng.poisson(np.maximum(1,mean))})
