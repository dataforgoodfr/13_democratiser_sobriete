from datetime import datetime, UTC
import logging
from urllib.parse import urlparse

from sqlalchemy import text
from sqlmodel import select, or_

from library.database import get_session
from library.database.models import ScrapingQueue


def get_papers_to_scrape(
    limit: int | None = None,
    resume_from: datetime | None = None,
    retry_failed_before: datetime | None = None,
    min_host_success: float | None = None,
) -> list[ScrapingQueue]:
    """
    Default: papers never attempted.
    retry_failed_before: instead, papers whose last attempt failed before that
    datetime. The job rewrites scraped_at on every attempt, so a restarted
    retry skips what it already retried. min_host_success (0-1) keeps only
    hosts whose past success rate reaches that level: retrying a host that
    never served a PDF is wasted requests.
    """
    with get_session() as session:
        if retry_failed_before:
            stmt = select(ScrapingQueue).where(
                ScrapingQueue.scraping_attempted == True,  # noqa: E712
                ScrapingQueue.scraping_successful == False,  # noqa: E712
                ScrapingQueue.pdf_url != None,  # noqa: E711
                ScrapingQueue.scraped_at < retry_failed_before,
            )
            papers = session.exec(stmt).all()
            if min_host_success is not None:
                rows = session.connection().execute(text(
                    "select split_part(split_part(pdf_url,'//',2),'/',1) as host, "
                    "avg(case when scraping_successful then 1.0 else 0.0 end) as rate "
                    "from scraping_queue where scraping_attempted group by 1"
                )).all()  # read-only aggregate
                good = {host for host, rate in rows if rate >= min_host_success}
                papers = [p for p in papers if urlparse(p.pdf_url).netloc in good]
            return papers[:limit] if limit else papers
        if resume_from:
            # sometimes the script enters an error mode where all downloads fail
            # this mode is to retry all papers that were scraped after a certain datetime
            stmt = select(ScrapingQueue).where(
                or_(
                    ScrapingQueue.scraped_at >= resume_from,
                    ScrapingQueue.scraping_attempted == False,  # noqa: E712
                )
            )
        else:
            stmt = select(ScrapingQueue).where(ScrapingQueue.scraping_attempted == False)  # noqa: E712

        stmt = stmt.limit(limit)
        papers_to_scrape = session.exec(stmt).all()
        return papers_to_scrape


def mark_paper_scraped(openalex_id: str, download_path: str, used_selenium: bool):
    with get_session() as session:
        try:
            stmt = select(ScrapingQueue).where(ScrapingQueue.openalex_id == openalex_id)
            paper = session.exec(stmt).first()

            if paper:
                paper.scraping_attempted = True
                paper.scraping_successful = True
                paper.download_path = download_path
                paper.required_selenium = used_selenium
                paper.scraped_at = datetime.now(UTC)
                paper.error_message = None  # Clear any previous error
                session.add(paper)

            session.commit()
            logging.info(f"Marked {openalex_id} as scraped")

        except Exception as e:
            session.rollback()
            logging.error(f"Failed to mark paper as scraped: {e}")


def mark_paper_failed(openalex_id: str, error_message: str, used_selenium: bool):
    with get_session() as session:
        try:
            stmt = select(ScrapingQueue).where(ScrapingQueue.openalex_id == openalex_id)
            paper = session.exec(stmt).first()

            if paper:
                paper.scraping_attempted = True
                paper.scraping_successful = False
                paper.required_selenium = used_selenium
                paper.scraped_at = datetime.now(UTC)
                paper.error_message = error_message
                session.add(paper)

            session.commit()
            logging.info(f"Marked {openalex_id} as failed: {error_message}")

        except Exception as e:
            session.rollback()
            logging.error(f"Failed to mark paper as failed: {e}")


def get_scraping_stats():
    with get_session() as session:
        stmt = select(ScrapingQueue.id)
        total = len(session.exec(stmt).all())

        scraped_stmt = select(ScrapingQueue.id).where(ScrapingQueue.scraping_successful == True)  # noqa: E712
        scraped = len(session.exec(scraped_stmt).all())

        failed_stmt = select(ScrapingQueue.id).where(ScrapingQueue.scraping_successful == False)  # noqa: E712
        failed = len(session.exec(failed_stmt).all())

        # Pending = total papers - successfully scraped papers
        pending = total - scraped

        return {"total": total, "scraped": scraped, "failed": failed, "pending": pending}
