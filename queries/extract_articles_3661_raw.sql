-- 世芯-KY (company_id 3661) raw articles from bda2026.stock_text
-- Study window: post_time in [2023-03-01, 2025-03-01)
-- Main posts only, non-trivial content, keyword match on title or content.
-- NOTE: %% in LIKE patterns is required so PyMySQL does not treat % as printf-style placeholders.

SELECT
    no,
    post_time,
    DATE(post_time) AS article_date,
    title,
    content,
    TRIM(
        CONCAT(
            IFNULL(NULLIF(TRIM(title), ''), ''),
            ' ',
            IFNULL(NULLIF(TRIM(content), ''), '')
        )
    ) AS clean_raw_text,
    s_name,
    page_url
FROM bda2026.stock_text
WHERE post_time >= '2023-03-01'
  AND post_time < '2025-03-01'
  AND (content_type = 'main' OR content_type IS NULL)
  AND content IS NOT NULL
  AND CHAR_LENGTH(TRIM(content)) > 50
  AND (
        title LIKE '%%世芯%%' OR content LIKE '%%世芯%%'
     OR title LIKE '%%世芯-KY%%' OR content LIKE '%%世芯-KY%%'
     OR title LIKE '%%世芯KY%%' OR content LIKE '%%世芯KY%%'
     OR title LIKE '%%世芯－KY%%' OR content LIKE '%%世芯－KY%%'
     OR title LIKE '%%Alchip%%' OR content LIKE '%%Alchip%%'
     OR title LIKE '%%Alchip Technologies%%' OR content LIKE '%%Alchip Technologies%%'
     OR title LIKE '%%Alchip Taiwan%%' OR content LIKE '%%Alchip Taiwan%%'
     OR title LIKE '%%3661%%' OR content LIKE '%%3661%%'
     OR title LIKE '%%3661.TW%%' OR content LIKE '%%3661.TW%%'
     OR title LIKE '%%3661 TW%%' OR content LIKE '%%3661 TW%%'
     OR title LIKE '%%(3661)%%' OR content LIKE '%%(3661)%%'
     OR title LIKE '%%[3661]%%' OR content LIKE '%%[3661]%%'
  );
