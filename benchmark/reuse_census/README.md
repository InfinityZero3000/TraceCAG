# Reuse census (RQ1)

Đo mức lặp lại thật của artifact học tập trên production. Chỉ đọc, chỉ in số tổng hợp, không bao giờ in nội dung tin nhắn.

- `census.sql`: Postgres. Gồm cặp (bài tập, đáp án sai) lặp lại, và namespace của `learner_concept_states`.
- `census_mongo.js`: Mongo. Gồm câu hỏi Lexi lặp lại, và namespace/trạng thái của `learner_observation_spool`.
- Redis: `HGETALL v1:l1_shadow:stats` (db 1).

Tài khoản test (email hoặc username chứa test/smoke/example) bị loại khỏi mọi chỉ số. Với Mongo, truyền id của chúng qua `EXCLUDE`.

Kết quả lần đo 2026-11-30 ghi ở `docs/TRACE_CAG.md` §1.3.
