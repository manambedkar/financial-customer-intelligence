select
    f.customer_id,
    c.category,
    sum(f.amount) as spend,
    count(*) as txn_count
from {{ ref('fct_transactions') }} f
join {{ ref('dim_category') }} c on c.category_key = f.category_key
where f.is_refund = 0
group by f.customer_id, c.category
