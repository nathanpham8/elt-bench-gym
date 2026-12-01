with active_products as (
  select p.product_id, p.manufacturer, p.system_id, p.installed_area_sqft
  from elt.wall_fasteners.wall_products p
  where p.status = 'active'
),
demand as (
  select p.system_id, r.fastener_type,
         p.installed_area_sqft / 100 * r.fasteners_per_square as pieces,
         case when sf.sku is null or sf.status <> 'active' then 1 else 0 end as is_open
  from elt.wall_fasteners.wall_products p
  join elt.wall_fasteners.fastener_requirements r on r.product_id = p.product_id
  left join elt.wall_fasteners.fasteners sf on sf.sku = r.specified_sku
  where p.status = 'active'
),
products as (
  select s.system_id, s.system_name, count(p.product_id) as num_active_products,
         count(distinct p.manufacturer) as num_manufacturers
  from elt.wall_fasteners.wall_systems s
  left join active_products p on p.system_id = s.system_id
  group by s.system_id, s.system_name
),
totals as (
  select system_id, sum(pieces) as demand, sum(case when is_open = 1 then pieces else 0 end) as open_demand
  from demand group by system_id
),
by_type as (
  select system_id, fastener_type, sum(pieces) as pieces from demand group by system_id, fastener_type
),
ranked as (
  select system_id, fastener_type,
         row_number() over (partition by system_id order by pieces desc, fastener_type) as rn
  from by_type
)
select p.system_id, p.system_name, p.num_active_products, p.num_manufacturers,
       coalesce(t.demand, 0) as yearly_fastener_demand,
       coalesce(t.open_demand, 0) as open_fastener_demand,
       100.0 * t.open_demand / nullif(t.demand, 0) as open_demand_pct,
       k.fastener_type as top_fastener_type
from products p
left join totals t on t.system_id = p.system_id
left join ranked k on k.system_id = p.system_id and k.rn = 1
