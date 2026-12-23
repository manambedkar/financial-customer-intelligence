select
    cast({{ dbt.date_trunc('month', 'f.txn_date') }} as date) as month,
    c.category,
    sum(f.amount) as spend,
    count(*) as txn_count,
    count(distinct f.customer_id) as customers
from {{ ref('fct_transactions') }} f
join {{ ref('dim_category') }} c on c.category_key = f.category_key
group by 1, 2
