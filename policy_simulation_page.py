"""Streamlit page for rolling-origin demand forecasting and inventory simulation."""
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from policy_simulation_engine import (MODEL_OPTIONS, PolicySettings, rolling_backtest,
                                      demo_demand)


def load_demand_table(raw):
    data=raw.copy()
    if 'demand' not in data.columns:
        if len(data.columns)==1:
            data=data.rename(columns={data.columns[0]:'demand'})
        else:
            raise ValueError('Provide a demand column (and optional period or date).')
    if 'date' in data.columns:
        dates=pd.to_datetime(data['date'],errors='raise')
        if dates.duplicated().any() or not dates.is_monotonic_increasing:
            raise ValueError('Dates must be in chronological order without duplicates.')
        diffs=dates.diff().dropna()
        if len(diffs) and diffs.nunique()!=1:
            raise ValueError('Dates must use a regular time interval; fill missing periods first.')
    if 'period' in data.columns:
        periods=pd.to_numeric(data['period'], errors='raise')
        if not np.array_equal(periods.to_numpy(),np.arange(len(data))):
            raise ValueError('The period column must count consecutively from zero.')
    data['demand']=pd.to_numeric(data['demand'],errors='raise')
    if data['demand'].isna().any() or not np.isfinite(data['demand']).all() or (data['demand']<0).any():
        raise ValueError('Demand must be finite, nonnegative and without missing values.')
    if len(data)<10:raise ValueError('The dataset must contain at least 10 periods.')
    if 'period' not in data:data.insert(0,'period',np.arange(len(data)))
    return data


def histogram(df,field,name):
    base=alt.Chart(df).mark_bar(color='#508b9d').encode(
        x=alt.X(f'{field}:Q',bin=alt.Bin(maxbins=18),title=name),
        y=alt.Y('count():Q',title='Number of test windows'),
        tooltip=[alt.Tooltip('count():Q',title='Windows')])
    st.altair_chart(base.properties(height=255),use_container_width=True)


def show_policy_simulation():
    st.title('📈 Inventory Policy Simulation & Evaluation')
    st.caption('Rolling-origin out-of-sample backtesting · one product · recursively forecast demand · periodic-review order-up-to policy')
    st.info('Each run trains a new model using only the preceding history, simulates the next full test window, and resets inventory to your specified initial stock. Complete test windows do not overlap.')
    with st.expander('1 · Upload a raw demand time series',expanded=True):
        up=st.file_uploader('Demand CSV',type=['csv'],key='sim_demand_upload')
        example=st.checkbox('Use a synthetic example if no file is uploaded',value=True,key='sim_use_demo')
        if up is not None:
            try: data=load_demand_table(pd.read_csv(up))
            except Exception as exc:st.error(f'Demand CSV error: {exc}');st.stop()
        elif example:data=demo_demand()
        else:
            st.info('Upload a CSV with a demand column, optionally date or period.');st.stop()
        st.caption('Accepted columns: `demand`, optionally `period` (0,1,2,…) or regularly spaced `date`. One numeric column is also accepted. Rows must already be in chronological order.')
        st.dataframe(data.head(12),hide_index=True,use_container_width=True)
        st.caption(f'{len(data):,} periods · mean demand {data.demand.mean():.2f} · max demand {data.demand.max():.1f}')
        st.line_chart(data.set_index('period')['demand'],height=190)
        st.download_button('Download sample demand CSV',demo_demand().to_csv(index=False),'example_policy_demand.csv','text/csv',key='sim_demo_download')

    with st.expander('2 · Forecast model & inventory policy settings',expanded=True):
        left,right=st.columns(2)
        with left:
            st.markdown('**Demand forecasting**')
            model=st.selectbox('Forecasting model',MODEL_OPTIONS,index=1,key='sim_model')
            window=st.number_input('Lag/context window W',min_value=1,max_value=min(365,len(data)-3),value=min(8,len(data)-3),step=1,key='sim_window')
            st.caption('A one-step model is trained from W historical lags and called recursively for L + I future periods at each review.')
        with right:
            st.markdown('**Replenishment policy**')
            lead=st.number_input('Lead time L (full intervening periods)',min_value=0,max_value=365,value=2,step=1,key='sim_lead')
            interval=st.number_input('Order interval I',min_value=1,max_value=365,value=4,step=1,key='sim_interval')
            safety=st.number_input('Safety stock coefficient α',min_value=0.,max_value=5.,value=.20,step=.05,key='sim_safety')
            initial=st.number_input('Initial on-hand inventory (per test window)',min_value=0.,value=100.,step=10.,key='sim_initial')
        a,b,c=st.columns(3)
        train_default=min(max(int(window)+5,int(len(data)*.5)),len(data)-1)
        test_default=max(5,min(60,max(5,(len(data)-train_default)//3)))
        with a:train=st.number_input('Initial training periods',min_value=int(window)+2,max_value=max(int(window)+2,len(data)-1),value=max(int(window)+2,train_default),step=1,key='sim_train')
        with b:test=st.number_input('Test window length',min_value=1,max_value=len(data),value=min(test_default,len(data)),step=1,key='sim_test')
        with c:weight=st.slider('Stockout objective weight',min_value=0.,max_value=1.,value=.6,step=.05,key='sim_weight')
        st.caption('Inventory weight = 1 − stockout weight. No model is trained on the test window; the model is retrained at each new window using an expanding training sample.')
        st.warning('The simulation starts each test window with the specified on-hand inventory and **no outstanding orders**. This makes windows comparable but creates a start-up transient. Use a sufficiently long test window and inspect initial-period effects.')

    st.markdown('### 3 · Run rolling-origin evaluation')
    st.latex(r'Q_t=\max\left\{0,\left\lceil (1+\alpha)\sum_{h=L+1}^{L+I}\hat D_{t+h|t}-\hat S_{t+L|t}\right\rceil\right\}')
    st.caption('Orders are placed after demand in period t, only at test-relative periods 0, I, 2I, …; they arrive at the **start of t+L+1**. Existing future receipts are included in the projected stock; newly placed orders are not.')
    n_complete=max(0,(len(data)-int(train))//int(test))
    st.caption(f'Available complete non-overlapping test windows: **{n_complete}**. Incomplete final window is excluded.')
    if n_complete>50:
        st.warning('More than 50 model retrainings requested; this can be slow for neural networks and tree ensembles. Increase the test window length to reduce computation.')
    if not st.button('▶ Run policy backtest',type='primary',use_container_width=True,key='sim_run'):
        st.info('Configure the simulation above, then click Run policy backtest.')
        return
    try:
        settings=PolicySettings(lead_time=int(lead),review_interval=int(interval),
            safety_coefficient=float(safety), context_window=int(window),
            initial_inventory=float(initial),model=model,test_horizon=int(test),
            initial_train_periods=int(train),stockout_weight=float(weight))
        bar=st.progress(0,text='Fitting forecasting models and simulating inventory…')
        def update(i,n):bar.progress(i/n,text=f'Completed {i}/{n} test windows')
        with st.spinner('Backtesting…'):
            summary,trajectories=rolling_backtest(data['demand'].to_numpy(),settings,progress=update)
        bar.empty()
    except Exception as exc:
        st.error(f'Backtest failed: {exc}');return
    st.success(f'Completed {len(summary)} chronological out-of-sample test windows.')
    st.markdown('### 4 · Performance summary')
    metrics=[('Stockout frequency','stockout_rate'),('Fill rate','fill_rate'),('Normalized avg. inventory','normalized_inventory'),('Composite loss','loss')]
    cols=st.columns(4)
    for col,(label,key) in zip(cols,metrics):
        value=summary[key].mean()
        col.metric(f'Mean {label}',f'{value:.1%}' if key in ('stockout_rate','fill_rate') else f'{value:.3f}')
    st.caption('These are descriptive averages across test windows—not an iid confidence interval. Windows do not overlap, but outcomes may still be dependent through demand dynamics and shared training history.')
    a,b=st.columns(2)
    with a:histogram(summary,'stockout_rate','Stockout frequency per test window')
    with b:histogram(summary,'normalized_inventory','Avg. inventory / avg. demand')
    st.markdown('**Distribution summary across windows**')
    desc=summary[[x[1] for x in metrics]].describe(percentiles=[.05,.25,.5,.75,.95]).T
    st.dataframe(desc,use_container_width=True)
    st.markdown('**Performance over historical test windows**')
    trend=summary[['run','stockout_rate','normalized_inventory','loss']].melt(id_vars='run',var_name='metric',value_name='value')
    st.altair_chart(alt.Chart(trend).mark_line(point=True).encode(x=alt.X('run:O',title='Test window'),y=alt.Y('value:Q'),color='metric:N',tooltip=['run','metric',alt.Tooltip('value:Q',format='.3f')]).properties(height=280),use_container_width=True)
    st.dataframe(summary,hide_index=True,use_container_width=True)
    st.download_button('Download window-level performance',summary.to_csv(index=False),'policy_backtest_summary.csv','text/csv',key='sim_sum_download')
    st.markdown('### 5 · Inspect a simulated inventory trajectory')
    chosen=st.selectbox('Select backtest run',summary.run.astype(int).tolist(),key='sim_pick_run')
    tr=trajectories.loc[trajectories.run==chosen].copy()
    inventory_plot=tr[['period','ending_inventory','demand','fulfilled_sales']].melt(id_vars='period',var_name='series',value_name='units')
    st.altair_chart(alt.Chart(inventory_plot).mark_line().encode(x=alt.X('period:Q',title='Historical period'),y=alt.Y('units:Q'),color='series:N',tooltip=['period','series',alt.Tooltip('units:Q',format='.1f')]).properties(height=300),use_container_width=True)
    orders=tr[(tr.order_placed>0) | (tr.receipts>0)][['period','order_placed','receipts']]
    st.markdown('**Order placement and receipts**')
    if len(orders):
        st.altair_chart(alt.Chart(orders.melt('period',var_name='event',value_name='units')).mark_bar().encode(x='period:O',y='units:Q',color='event:N',tooltip=['period','event','units']).properties(height=220),use_container_width=True)
    else:st.caption('No positive orders or receipts in this window.')
    st.dataframe(tr,hide_index=True,use_container_width=True)
    st.download_button('Download all simulation trajectories',trajectories.to_csv(index=False),'policy_backtest_trajectories.csv','text/csv',key='sim_traj_download')

    with st.expander('6 · Methodology, assumptions, and interpretation'):
        st.markdown(r'''
**Forecast training.** In test run $b$, train exclusively on observations $0,\ldots,s_b-1$. A supervised sample has $W$ historical lags and the following period's demand as its target. Refit the selected model from scratch at each window. Moving average uses the most recent $W$ available observations and does not estimate trainable parameters.

**Recursive forecasts.** Starting at the end of a simulated period $t$, forecast demand at $t+1$ and append that forecast to the lagged input to forecast $t+2$, continuing for $L+I$ steps. Negative model predictions are clipped to zero.

**Test information.** The uploaded time series is assumed to represent unconstrained demand, which is used to calculate lost demand and evaluate the policy. However, only *fulfilled sales* are appended to forecasting features during the test window: if a stockout occurs, the model does not observe the portion of demand it could not serve. This intentionally introduces censoring in test-time features.

**Projected inventory.** Let $S_t$ be ending inventory and $R_u^{old}$ pipeline receipts from previously placed orders. The projected inventory just before the new order arrives is
$$\widehat S_{t+L|t}=S_t+\sum_{u=t+1}^{t+L}R_u^{old}-\sum_{h=1}^{L}\widehat D_{t+h|t}.$$
Negative projected inventory indicates projected shortage; the actual simulation uses lost sales and never allows physical inventory below zero. Consequently, the projection is a *net-stock approximation* and may result in conservative ordering when stockouts intervene.

**Order timing.** At the end of review period $t$, set target $T_t=(1+\alpha)\sum_{h=L+1}^{L+I}\widehat D_{t+h|t}$ and order $Q_t=\max(0,\lceil T_t-\widehat S_{t+L|t}\rceil)$. The order arrives at the start of period $t+L+1$. No additional order cap, order cost, partial receipt, returns, or supplier delay is simulated.

**Evaluation.** Stockout frequency is the share of test periods with at least one unfulfilled unit. Fill rate equals one minus total lost units divided by total demand. Normalized average inventory is mean ending stock divided by mean demand (with a tiny denominator floor). Composite loss is $w\cdot\mathrm{OOS}+(1-w)\cdot\mathrm{NormalizedInventory}$.

**Repeated test runs.** Expanding-window rolling-origin evaluation uses test windows of equal length without overlap. Each starts from the same user-entered initial stock, has an empty pipeline, and trains on all observations strictly before that window. The test windows share historical training data. Their results form an *empirical distribution across historical regimes*, not independently sampled realizations of a known population. Report percentiles descriptively rather than treating them as confidence intervals. For dependence-aware uncertainty estimation, a carefully designed blocked resampling procedure would be an additional future module.

**Limits.** Performance is sensitive to initial stock, window length, forecast misspecification, and historical demand regime. This is a backtest, not a guarantee about future inventory outcomes. The user is responsible for whether historical demand is measured correctly and whether the fixed lead-time and lost-sales assumptions fit their business.
''')
