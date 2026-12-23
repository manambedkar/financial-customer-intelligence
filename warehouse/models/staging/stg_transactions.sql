select
    cast(transaction_id as {{ dbt.type_string() }}) as transaction_id,
    cast(customer_id as {{ dbt.type_string() }}) as customer_id,
    cast(txn_date as date) as txn_date,
    cast(amount as numeric(18, 2)) as amount,
    cast(category as {{ dbt.type_string() }}) as category,
    cast(channel as {{ dbt.type_string() }}) as channel
from {{ source('raw', 'transactions') }}
