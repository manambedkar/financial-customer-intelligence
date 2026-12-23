-- What was known about each customer on three dates: today, one horizon ago, two horizons ago.
-- The two past snapshots carry a label (did they buy in the following horizon?), so the churn
-- model can train on the older one and be tested on the newer one without seeing the future.
{% set h = var('horizon_days') | int %}

with last_day as (
    select max(txn_date) as d from {{ ref('fct_transactions') }}
),
snapshots as (
    {% for i in range(3) %}
    select {{ i }} as periods_ago, cast({{ dbt.dateadd('day', -h * i, 'd') }} as date) as as_of from last_day
    {% if not loop.last %}union all{% endif %}
    {% endfor %}
),
history as (
    select
        s.periods_ago, s.as_of, t.*,
        {{ dbt.datediff('t.txn_date', 's.as_of', 'day') }} as days_ago
    from {{ ref('fct_transactions') }} t
    join snapshots s on t.txn_date <= s.as_of
),
features as (
    select
        periods_ago, as_of, customer_id,
        min(days_ago) as recency_days,
        max(days_ago) as tenure_days,
        count(*) as txn_count,
        sum(amount) as total_spend,
        avg(case when is_refund = 0 then amount end) as avg_ticket,
        max(amount) as max_ticket,
        coalesce(stddev_samp(case when is_refund = 0 then amount end), 0) as std_ticket,
        sum(case when days_ago < {{ h }} then 1 else 0 end) as txn_recent,
        sum(case when days_ago >= {{ h }} and days_ago < {{ 2 * h }} then 1 else 0 end) as txn_prev,
        sum(case when days_ago < {{ h // 2 }} then 1 else 0 end) as txn_last_half,
        sum(case when days_ago < {{ h }} then amount else 0 end) as spend_recent,
        sum(case when days_ago >= {{ h }} and days_ago < {{ 2 * h }} then amount else 0 end) as spend_prev,
        count(distinct txn_date) as active_days,
        count(distinct category_key) as n_categories,
        avg(cast(is_online as {{ dbt.type_float() }})) as online_share,
        avg(cast(is_weekend as {{ dbt.type_float() }})) as weekend_share,
        avg(cast(is_refund as {{ dbt.type_float() }})) as refund_share
    from history
    group by periods_ago, as_of, customer_id
),
outcome as (
    select s.periods_ago, t.customer_id, count(*) as purchases_after
    from snapshots s
    join {{ ref('fct_transactions') }} t
      on t.txn_date > s.as_of
     and t.txn_date <= cast({{ dbt.dateadd('day', h, 's.as_of') }} as date)
    where s.periods_ago > 0
    group by s.periods_ago, t.customer_id
)
select
    f.*,
    case when f.active_days > 1
         then cast(f.tenure_days - f.recency_days as {{ dbt.type_float() }}) / (f.active_days - 1) end as avg_gap_days,
    case when f.spend_prev > 0 then f.spend_recent / f.spend_prev - 1 end as spend_change,
    case when f.periods_ago = 0 then null
         when o.purchases_after is null then 1 else 0 end as churned
from features f
left join outcome o on o.periods_ago = f.periods_ago and o.customer_id = f.customer_id
