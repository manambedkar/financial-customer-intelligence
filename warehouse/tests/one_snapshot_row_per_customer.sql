select customer_id, periods_ago from {{ ref('customer_snapshots') }}
group by customer_id, periods_ago having count(*) > 1
