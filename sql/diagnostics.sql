-- Inspectors can compare the unfiltered book, snapshot and outcome population.
COPY (
 WITH timeline AS (
 SELECT *, lead(year) over w AS next_year, lead(policy_status) over w AS next_state,
 sum(total_claims) over (PARTITION BY insured_id ORDER BY year ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS recent,
 policy_status='A' and total_exposure>0 and total_premium>0 AS eligible
 FROM history WINDOW w AS (PARTITION BY insured_id ORDER BY year)
 )
 SELECT year, count(*) AS original, sum(eligible::int) AS eligible,
 sum((eligible and coalesce(next_year=year+1,false))::int) AS matched,
 sum(case when eligible and next_year=year+1 and next_state='A' then 1 else 0 end) AS continued,
 sum(total_premium) AS EUR_total, sum(total_premium) filter(where eligible) AS EUR_eligible,
 sum(total_incurred) AS losses_total, sum(total_incurred) filter(where eligible) AS losses_eligible,
 avg(recent) AS mean_recent_claims
 FROM timeline GROUP BY year ORDER BY year
) TO 'artifacts/stages.csv' (HEADER);
