-- At the close of year t, score active policies for t+1.
CREATE TABLE history AS
SELECT *, lag(total_claims) over w as prior_count,
 row_number() over w as observed_years
FROM motor WINDOW w AS (PARTITION BY insured_id ORDER BY year);

COPY (
 SELECT h.insured_id AS id,h.year,h.policy_type as cover,h.vehicle_age as age,
 h.vehicle_value as vehicle,h.payment_frequency as payment,h.bonus_score as bonus,
 h.fuel_type as fuel,h.total_claims as claims,h.total_incurred as losses,
 h.total_exposure as exposure,h.total_premium as premium,h.observed_years as tenure,
 coalesce(h.prior_count,0) as earlier_claims,
 n.total_claims as count_next,n.total_incurred as loss_next,
 n.total_exposure as years_next,n.total_premium as premium_next,
 CASE WHEN n.policy_status='A' THEN 1 WHEN n.policy_status='C' THEN 0 END as persist
 FROM history h LEFT JOIN history n ON n.insured_id=h.insured_id AND n.year=h.year+1
 WHERE h.policy_status='A' AND h.total_exposure>0 AND h.total_premium>0
 ORDER BY h.year,h.insured_id
) TO 'data/cohort.parquet' (FORMAT PARQUET);
