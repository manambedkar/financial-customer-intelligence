-- Money must not appear or vanish between the raw file and the marts.
with a as (select sum(amount) as v from {{ ref('stg_transactions') }}),
     b as (select sum(total_spend) as v from {{ ref('customer_snapshots') }} where periods_ago = 0),
     c as (select sum(spend) as v from {{ ref('monthly_category_spend') }})
select a.v as raw_total, b.v as snapshot_total, c.v as monthly_total
from a cross join b cross join c
where abs(a.v - b.v) > 0.01 * (1 + abs(a.v) / 1000000) or abs(a.v - c.v) > 0.01 * (1 + abs(a.v) / 1000000)
