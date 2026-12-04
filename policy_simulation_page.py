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


def performance_distribution(df, field, label, mode='Automatic'):
    """Small samples: ordered observations. Larger samples: genuine count histogram.

    Histogram counts are created explicitly so hover identifies bin membership.
    """
    values = df[field].to_numpy(dtype=float)
    if not len(values):
        return
    use_points = mode == 'Individual windows' or (mode == 'Automatic' and len(values) < 10)
    if use_points:
        points = df[['run', field]].copy()
        points['run_label'] = 'Run ' + points['run'].astype(int).astype(str)
        # Quantitative x makes the distribution's spread visible; categorical y preserves each run.
        chart = alt.Chart(points).mark_circle(size=110, color='#508b9d').encode(
            x=alt.X(f'{field}:Q', title=label, scale=alt.Scale(zero=False)),
            y=alt.Y('run_label:N', title='Test window', sort=alt.SortField(field='run', order='ascending')),
            tooltip=[alt.Tooltip('run:O', title='Run'),
                     alt.Tooltip(f'{field}:Q', title=label, format='.4f')]
        ).properties(height=max(170, min(360, 36*len(points)+45)))
        st.altair_chart(chart, use_container_width=True)
        st.caption(f'{len(values)} windows: individual results are shown instead of a sparsely populated histogram.')
        return

    if np.isclose(values.min(), values.max()):
        half=max(abs(values[0])*.05, .005)
        edges=np.array([values[0]-half, values[0]+half])
    else:
        n_bins=min(12, max(4, int(np.ceil(np.sqrt(len(values))))))
        edges=np.linspace(values.min()-1e-9, values.max()+1e-9, n_bins+1)
    bins=np.clip(np.searchsorted(edges, values, side='right')-1, 0, len(edges)-2)
    rows=[]
    for k in range(len(edges)-1):
        mask=bins==k
        runids=df.loc[mask,'run'].astype(int).tolist()
        rows.append({'bin_start':float(edges[k]), 'bin_end':float(edges[k+1]),
                     'n_windows':len(runids),
                     'runs':', '.join(map(str,runids)) if runids else 'None',
                     'range':f'{edges[k]:.4f} – {edges[k+1]:.4f}'})
    bars=alt.Chart(pd.DataFrame(rows)).mark_bar(color='#508b9d').encode(
        x=alt.X('bin_start:Q', title=label, scale=alt.Scale(zero=False)),
        x2='bin_end:Q',
        y=alt.Y('n_windows:Q', title='Number of test windows',
                scale=alt.Scale(zero=True), axis=alt.Axis(tickMinStep=1)),
        tooltip=[alt.Tooltip('range:N',title='Value interval'),
                 alt.Tooltip('n_windows:Q',title='Window count'),
                 alt.Tooltip('runs:N',title='Run IDs')])
    markers=pd.DataFrame({'value':[float(np.mean(values)),float(np.median(values))],
                          'statistic':['Mean','Median']})
    rules=alt.Chart(markers).mark_rule(strokeDash=[5,4],strokeWidth=2).encode(
        x='value:Q', color=alt.Color('statistic:N',
            scale=alt.Scale(domain=['Mean','Median'],range=['#be6a30','#7356a5'])),
        tooltip=['statistic:N',alt.Tooltip('value:Q',format='.4f')])
    st.altair_chart((bars+rules).properties(height=255).resolve_scale(x='shared'),
                    use_container_width=True)
    st.caption(f'{len(values)} windows · Mean and median shown by dashed reference lines.')


def historical_window_bars(summary):
    """Three side-by-side bar plots with independent scales and readable units."""
    plots=[('stockout_rate','Stockout frequency','%'),
           ('normalized_inventory','Avg. inventory / avg. demand','ratio'),
           ('loss','Composite loss','loss')]
    cols=st.columns(3)
    for col,(field,label,kind) in zip(cols,plots):
        plot_data=summary[['run',field]].copy()
        if kind=='%':
            plot_data['display_value']=plot_data[field]*100
            unit='%'
        else:
            plot_data['display_value']=plot_data[field]
            unit=''
        with col:
            st.caption(label)
            chart=alt.Chart(plot_data).mark_bar(color='#508b9d').encode(
                x=alt.X('run:O', title='Test window',
                        axis=alt.Axis(labelAngle=0)),
                y=alt.Y('display_value:Q', title=('Percent (%)' if kind=='%' else label),
                        scale=alt.Scale(zero=True)),
                tooltip=[alt.Tooltip('run:O',title='Run'),
                         alt.Tooltip('display_value:Q',title=label,format='.2f')]
            ).properties(height=275)
            st.altair_chart(chart,use_container_width=True)


def results_signature(data, model, window, lead, interval, safety, initial, train,
                      test, weight, n_windows, selection):
    # Hash the actual data, not only the upload filename. If settings change,
    # existing results are retained but marked stale until the user reruns.
    import hashlib
    payload=np.ascontiguousarray(data['demand'].to_numpy(float)).tobytes()
    data_hash=hashlib.sha256(payload).hexdigest()
    return (data_hash, model, int(window),int(lead),int(interval),float(safety),
            float(initial),int(train),int(test),float(weight),int(n_windows),selection)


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

    n_complete=max(0,(len(data)-int(train))//int(test))
    st.markdown('**Repeated evaluation design**')
    select_a,select_b=st.columns(2)
    with select_a:
        selected_n=st.number_input('Number of chronological out-of-sample test windows',
            min_value=1,max_value=max(1,n_complete),value=min(5,max(1,n_complete)),step=1,
            key='sim_n_windows')
    with select_b:
        selection=st.selectbox('Which windows?',('Most recent','Earliest'),key='sim_window_selection',
            help='Select from complete, non-overlapping windows after the initial training period.')
    st.caption(f'{n_complete} complete windows available. The app uses {selected_n} '+
               f'{selection.lower()} windows, preserving chronological run IDs within the selected subset. '+
               'A partial final test window is not evaluated.')
    signature=results_signature(data,model,window,lead,interval,safety,initial,train,
                                test,weight,selected_n,selection)

    st.markdown('### 3 · Run rolling-origin evaluation')
    st.caption('Orders are placed after demand in period t, only at test-relative periods 0, I, 2I, …; they arrive at the **start of t+L+1**. Existing future receipts are included in the projected stock; newly placed orders are not.')
    if selected_n>50:
        st.warning('More than 50 model retrainings requested; this can be slow for neural networks and tree ensembles. Increase the test window length to reduce computation.')
    clicked=st.button('▶ Run policy backtest',type='primary',use_container_width=True,key='sim_run')
    if clicked:
        if n_complete<1:
            st.error('No complete test windows. Reduce initial training size or test window length.')
            return
        try:
            settings=PolicySettings(lead_time=int(lead),review_interval=int(interval),
                safety_coefficient=float(safety), context_window=int(window),
                initial_inventory=float(initial),model=model,test_horizon=int(test),
                initial_train_periods=int(train),stockout_weight=float(weight),
                max_windows=int(selected_n),window_selection=selection)
            bar=st.progress(0,text='Fitting forecasting models and simulating inventory…')
            def update(i,n):bar.progress(i/n,text=f'Completed {i}/{n} test windows')
            with st.spinner('Backtesting…'):
                summary,trajectories=rolling_backtest(data['demand'].to_numpy(),settings,progress=update)
            bar.empty()
            st.session_state['sim_results']={'signature':signature,
                'summary':summary,'trajectories':trajectories}
        except Exception as exc:
            st.error(f'Backtest failed: {exc}')
            return
    stored=st.session_state.get('sim_results')
    if stored is None:
        st.info('Configure the simulation above, then click Run policy backtest.')
        return
    if stored['signature']!=signature:
        st.warning('The input data or settings have changed since this backtest was run. '
                   'The results below are from the previous configuration. '
                   'Click **Run policy backtest** to recompute.')
    summary=stored['summary']
    trajectories=stored['trajectories']
    st.success(f'Displaying {len(summary)} completed chronological out-of-sample test windows.')
    st.markdown('### 4 · Performance summary')
    metrics=[('Stockout frequency','stockout_rate'),('Fill rate','fill_rate'),('Normalized avg. inventory','normalized_inventory'),('Composite loss','loss')]
    cols=st.columns(4)
    for col,(label,key) in zip(cols,metrics):
        value=summary[key].mean()
        col.metric(f'Mean {label}',f'{value:.1%}' if key in ('stockout_rate','fill_rate') else f'{value:.3f}')
    st.caption('These are descriptive averages across test windows—not an iid confidence interval. Windows do not overlap, but outcomes may still be dependent through demand dynamics and shared training history.')
    st.markdown('**Demand forecasting accuracy**')
    st.caption('Training metrics are in-sample fitted one-step predictions using actual historical demand lags. '
               'Test metrics are out-of-sample one-step predictions made before each period is observed, '
               'using previous fulfilled sales as test-time lags. '
               'The ordering policy uses recursive multi-step forecasts, which these one-step metrics do not directly measure.')
    train_cols=st.columns(4)
    for col,key,label in zip(train_cols,('train_rmse','train_mae','train_wape','train_bias'),
                              ('Training RMSE','Training MAE','Training WAPE','Training bias')):
        val=summary[key].mean()
        col.metric(label, f'{val:.1%}' if key.endswith('wape') else f'{val:.3f}')
    test_cols=st.columns(4)
    for col,key,label in zip(test_cols,('test_rmse','test_mae','test_wape','test_bias'),
                              ('Test RMSE','Test MAE','Test WAPE','Test bias')):
        val=summary[key].mean()
        col.metric(label, f'{val:.1%}' if key.endswith('wape') else f'{val:.3f}')
    st.dataframe(summary[['run','train_size','test_start','test_end',
        'train_rmse','train_mae','train_wape','train_bias',
        'test_rmse','test_mae','test_wape','test_bias']],hide_index=True,use_container_width=True)
    st.markdown('**Inventory performance distributions**')
    distribution_mode=st.radio('Distribution display',
        ['Automatic','Individual windows','Histogram'],horizontal=True,
        key='sim_distribution_mode',
        help='Automatic shows individual window observations for fewer than 10 runs; otherwise a histogram.')
    a,b=st.columns(2)
    with a:performance_distribution(summary,'stockout_rate','Stockout frequency',distribution_mode)
    with b:performance_distribution(summary,'normalized_inventory','Avg. inventory / avg. demand',distribution_mode)
    st.markdown('**Distribution summary across windows**')
    desc=summary[[x[1] for x in metrics]].describe(percentiles=[.05,.25,.5,.75,.95]).T
    st.dataframe(desc,use_container_width=True)
    st.markdown('**Performance over historical test windows**')
    st.caption('Bar charts use separate vertical scales, so stockout frequency is not hidden by the larger inventory ratio.')
    historical_window_bars(summary)
    st.dataframe(summary,hide_index=True,use_container_width=True)
    st.download_button('Download window-level performance',summary.to_csv(index=False),'policy_backtest_summary.csv','text/csv',key='sim_sum_download')
    st.markdown('### 5 · Inspect a simulated inventory trajectory')
    chosen=st.selectbox('Select backtest run',summary.run.astype(int).tolist(),key='sim_pick_run')
    tr=trajectories.loc[trajectories.run==chosen].copy()
    inventory_plot=tr[['period','ending_inventory','demand','fulfilled_sales','one_step_forecast']].melt(id_vars='period',var_name='series',value_name='units')
    st.altair_chart(alt.Chart(inventory_plot).mark_line().encode(x=alt.X('period:Q',title='Historical period'),y=alt.Y('units:Q'),color='series:N',tooltip=['period','series',alt.Tooltip('units:Q',format='.1f')]).properties(height=300),use_container_width=True)
    orders=tr[(tr.order_placed>0) | (tr.receipts>0)][['period','order_placed','receipts']]
    st.markdown('**Order placement and receipts**')
    if len(orders):
        st.altair_chart(alt.Chart(orders.melt('period',var_name='event',value_name='units')).mark_bar().encode(x='period:O',y='units:Q',color='event:N',tooltip=['period','event','units']).properties(height=220),use_container_width=True)
    else:st.caption('No positive orders or receipts in this window.')
    st.dataframe(tr,hide_index=True,use_container_width=True)
    st.download_button('Download all simulation trajectories',trajectories.to_csv(index=False),'policy_backtest_trajectories.csv','text/csv',key='sim_traj_download')

    st.info('For the mathematical derivation, forecasting metrics, simulation conventions, '
            'rolling-origin selection and interpretation, open **Methodology & computation** '
            'from the sidebar → **Inventory policy simulation** section.')
