"""Solve runs and eval runs.

Revision ID: 0002
Revises: 0001
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE solve_runs (
            id                uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            created_at        timestamptz NOT NULL DEFAULT now(),
            question_id       uuid REFERENCES questions(id) ON DELETE SET NULL,
            config            jsonb NOT NULL,
            input_kind        text NOT NULL,
            problem           jsonb,
            answer            text,
            verified          boolean NOT NULL,
            stop_reason       text,
            attempts          jsonb NOT NULL,
            verdicts          jsonb NOT NULL,
            evidence          jsonb NOT NULL,
            explanation       jsonb,
            steps             jsonb NOT NULL,
            prompt_tokens     int NOT NULL,
            completion_tokens int NOT NULL,
            seconds           real NOT NULL,
            trace_id          text,
            error             text
        )
        """
    )
    op.execute("CREATE INDEX solve_runs_created_idx ON solve_runs (created_at DESC)")
    op.execute(
        """
        CREATE TABLE eval_runs (
            id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
            name        text NOT NULL UNIQUE,
            config      jsonb NOT NULL,
            created_at  timestamptz NOT NULL DEFAULT now(),
            summary     jsonb
        )
        """
    )
    op.execute(
        """
        CREATE TABLE eval_results (
            run_id       uuid NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
            item_id      text NOT NULL,
            question_id  uuid REFERENCES questions(id) ON DELETE SET NULL,
            solve_run_id uuid REFERENCES solve_runs(id) ON DELETE SET NULL,
            subject      text NOT NULL,
            qtype        text NOT NULL,
            predicted    text,
            gold         text,
            verified     boolean NOT NULL,
            marks        real NOT NULL,
            max_marks    real NOT NULL,
            seconds      real NOT NULL,
            tokens       int NOT NULL,
            detail       jsonb NOT NULL DEFAULT '{}',
            created_at   timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (run_id, item_id)
        )
        """
    )


def downgrade() -> None:
    for table in ("eval_results", "eval_runs", "solve_runs"):
        op.execute(f"DROP TABLE IF EXISTS {table}")
