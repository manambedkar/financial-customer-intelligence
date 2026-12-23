-- Separate from the category table because active customers cannot be summed across categories.
select
    cast({{ dbt.date_trunc('month', 'txn_date') }} as date) as month,
    sum(amount) as spend,
    count(*) as txn_count,
    count(distinct customer_id) as active_customers
from {{ ref('fct_transactions') }}
group by 1
