Feature: Branch-safe forking keeps rollout groups statistically independent

  Scenario: Naive forks share PRNG state and collapse the group
    Given a checkpoint seeded at 42 warmed up 100 steps
    When I fork 8 children naively and roll out 128 draws
    Then the rollouts are identical
    And the effective sample size is 1

  Scenario: Resealed forks are independent
    Given a checkpoint seeded at 42 warmed up 100 steps
    When I fork 8 children with reseal and roll out 256 draws
    Then the rollouts differ
    And the effective sample size is at least 6

  Scenario: Naive forking yields a degenerate GRPO group
    Given a checkpoint seeded at 42 warmed up 100 steps
    When I fork 8 children naively and roll out 256 draws
    Then the GRPO group is degenerate

  Scenario: Resealed forking yields a usable GRPO group
    Given a checkpoint seeded at 42 warmed up 100 steps
    When I fork 8 children with reseal and roll out 256 draws
    Then the GRPO group is not degenerate
