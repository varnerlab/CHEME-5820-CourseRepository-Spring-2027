# instructor/validation/test_checkin.jl
include(joinpath(@__DIR__, "..", "..", "Include.jl"))
include(joinpath(@__DIR__, "..", "checkin", "check.jl"))
using Test, CSV, DataFrames

@testset "checkin_case" begin
    @test checkin_case(4821, 10) == 10
    @test checkin_case(4822, 10) == 9
    @test checkin_case(1000, 50) == 1
    @test checkin_case(9999, 37) == 10
    @test all(code -> 1 <= checkin_case(code, 37) <= 37, 1000:9999)
    @test_throws ArgumentError checkin_case(0, 10)     # the placeholder left in the cell
    @test_throws "four-digit number on the board" checkin_case(0, 10)
    @test_throws ArgumentError checkin_case(999, 10)
    @test_throws ArgumentError checkin_case(10000, 10)
    @test_throws ArgumentError checkin_case(4821, 0)
end

@testset "checking a Canvas export" begin
    root = mktempdir()
    meeting = joinpath(root, "weeks", "week-99", "L99b")
    mkpath(meeting)
    write(joinpath(meeting, "Include.jl"), "checkin_number(session_code) = round(session_code / 7; digits = 3)\n")
    @test expected_number(root, "L99b", 4821) == 688.714
    @test_throws ArgumentError expected_number(root, "L98b", 4821)

    @test parse_answer("<p> 688.714 </p>") == 688.714
    @test parse_answer("<p>688.714&nbsp;</p>") == 688.714 # the Canvas editor adds non-breaking spaces
    @test parse_answer("<p>688.714</p>\n<p>&nbsp;</p>") == 688.714 # and empty paragraphs
    @test parse_answer("688.714.") == 688.714
    @test parse_answer("The number is 688.714") == 688.714
    @test parse_answer("-1.25") == -1.25 # a check-in number can be negative
    @test parse_answer("about 700") == 700.0 # readable, but it does not match
    @test parse_answer("688.714 or 688.7") === nothing # two numbers: unreadable
    @test parse_answer("I forgot") === nothing
    @test parse_answer(missing) === nothing

    export_path = joinpath(root, "export.csv")
    CSV.write(export_path, DataFrame(
        "name" => ["Ada", "Ben", "Cy", "Di"],
        "id" => [1, 2, 3, 4],
        "123: Check-in number: type the number that the last cell of the lab printed." =>
            ["688.714", "<p>688.7</p>", "", "<p>688.714&nbsp;</p>"],
        "124: Who did you work with?" => ["Ben", "Ada", "Ada", "Cy"]))
    result = check_export(export_path, 688.714)
    @test result.name == ["Ada", "Ben", "Cy", "Di"]
    @test result.matches == [true, false, false, true]
    @test result.readable == [true, true, false, true]
    @test_throws ArgumentError find_answer_column(DataFrame("name" => ["Ada"]))
end
