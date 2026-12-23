{% macro is_weekend(col) %}{{ return(adapter.dispatch('is_weekend')(col)) }}{% endmacro %}
{% macro default__is_weekend(col) %}(extract(dow from {{ col }}) in (0, 6)){% endmacro %}
{% macro bigquery__is_weekend(col) %}(extract(dayofweek from {{ col }}) in (1, 7)){% endmacro %}
