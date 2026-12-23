-- One row per customer who has a transaction. Attributes are null when no customer file was given.
with activity as (
    select customer_id, min(txn_date) as first_txn_date, max(txn_date) as last_txn_date
    from {{ ref('stg_transactions') }}
    group by customer_id
)
select a.customer_id, c.age, c.income, c.credit_score, c.city, a.first_txn_date, a.last_txn_date
from activity a
left join {{ ref('stg_customers') }} c on c.customer_id = a.customer_id
