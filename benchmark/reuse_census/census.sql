-- RQ1 (docs/TRACE_CAG.md §1.3): how often do learning artifacts repeat? Read-only, aggregates only.
-- Test accounts are excluded the same way everywhere: email/username contains test, smoke or example.
with real as (
  select id from users
  where not (email ilike '%test%' or email ilike '%smoke%' or email ilike '%example%' or coalesce(username,'') ilike '%test%')
),
wrong as (
  select la.lesson_id, qa.question_id, lower(trim(coalesce(qa.user_answer,''))) ans, la.user_id
  from question_attempts qa join lesson_attempts la on la.id = qa.lesson_attempt_id
  where not qa.is_correct and la.user_id in (select id from real)
),
pairs as (select lesson_id, question_id, ans, count(*) n, count(distinct user_id) u from wrong group by 1,2,3)
select 'exercise_wrong_pairs' as metric,
       (select count(distinct user_id) from wrong) as learners,
       sum(n) as wrong_answers, count(*) as distinct_pairs,
       sum(n) - count(*) as cache_hits_upper_bound
from pairs;

with real as (
  select id from users
  where not (email ilike '%test%' or email ilike '%smoke%' or email ilike '%example%' or coalesce(username,'') ilike '%test%')
)
select 'concept_state_namespaces', split_part(concept_id, ':', 1) ns, count(*) rows_, count(distinct user_id) learners
from learner_concept_states where user_id in (select id from real) group by 2 order by 3 desc;
