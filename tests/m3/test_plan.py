from query.plan import QueryPlan


def test_plan_to_dict():
    plan = QueryPlan(
        operation="SELECT",
        table="students",
        details="id, name",
        estimated_cost=10,
    )

    result = plan.to_dict()

    assert result["operation"] == "SELECT"
    assert result["table"] == "students"
    assert result["details"] == "id, name"
    assert result["estimated_cost"] == 10
    assert result["children"] == []


def test_plan_with_children():
    scan = QueryPlan(
        operation="TABLE SCAN",
        table="students",
        estimated_cost=100,
    )

    plan = QueryPlan(
        operation="SELECT",
        details="id > 5",
        estimated_cost=20,
        children=(scan,),
    )

    result = plan.to_dict()

    assert result["children"][0]["operation"] == "TABLE SCAN"
    assert result["children"][0]["table"] == "students"


def test_plan_visualization():
    scan = QueryPlan(
        operation="TABLE SCAN",
        table="students",
        estimated_cost=100,
    )

    plan = QueryPlan(
        operation="SELECT",
        details="id > 5",
        estimated_cost=20,
        children=(scan,),
    )

    output = plan.visualize()

    assert "SELECT" in output
    assert "TABLE SCAN" in output
    assert "students" in output
    assert "cost=20" in output
    assert "cost=100" in output


def test_plan_with_multiple_children():
    left = QueryPlan(operation="TABLE SCAN", table="students")
    right = QueryPlan(operation="TABLE SCAN", table="departments")

    plan = QueryPlan(
        operation="HASH JOIN",
        details="students.id = departments.id",
        children=(left, right),
    )

    output = plan.visualize()

    assert "HASH JOIN" in output
    assert "students" in output
    assert "departments" in output
    assert "├──" in output
    assert "└──" in output
