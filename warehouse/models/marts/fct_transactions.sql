-- Grain: one row per transaction. Negative amounts are refunds.
select
    t.transaction_id,
    t.customer_id,
    c.category_key,
    t.txn_date,
    t.amount,
    case when t.amount < 0 then 1 else 0 end as is_refund,
    case when t.channel is null then null when t.channel = 'online' then 1 else 0 end as is_online,
    case when {{ is_weekend('t.txn_date') }} then 1 else 0 end as is_weekend
from {{ ref('stg_transactions') }} t
join {{ ref('dim_category') }} c on c.category = t.category
