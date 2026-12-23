select
    cast(customer_id as {{ dbt.type_string() }}) as customer_id,
    cast(age as {{ dbt.type_float() }}) as age,
    cast(income as {{ dbt.type_float() }}) as income,
    cast(credit_score as {{ dbt.type_float() }}) as credit_score,
    cast(city as {{ dbt.type_string() }}) as city
from {{ source('raw', 'customers') }}
