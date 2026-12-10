# ------------------------------------------------------------------------------------------------ #
# Compute.jl
#
# The integer codes of the categorical fields of the credit file, data/credit_score_dataset.csv
# (the L8b lab).
#
# Functions:
#   convertcreditscore(s)       Credit_Score: Poor 1, Standard 2, Good 3
#   convertcreditmix(s)         Credit_Mix: Bad -1, Standard 0, Good 1
#   convertcreditbehavior(s)    Payment_Behaviour: six spending and payment levels, 1 to 6
# ------------------------------------------------------------------------------------------------ #

"""
    convertcreditscore(s::Any) -> Int64

Convert a `Credit_Score` value to its class label: `Poor` is `1`, `Standard` is `2`, and `Good` is `3`.
"""
function convertcreditscore(s::Any)::Int64

    score = nothing;
    if (s == "Poor")
        score = 1;
    elseif (s == "Standard")
        score = 2;
    elseif (s == "Good")
        score = 3;
    end
    return score;
end

"""
    convertcreditmix(s::Any) -> Int64

Convert a `Credit_Mix` value to an integer: `Bad` is `-1`, `Standard` is `0`, and `Good` is `1`.
"""
function convertcreditmix(s::Any)::Int64

    score = nothing;
    if (s == "Bad")
        score = -1;
    elseif (s == "Standard")
        score = 0;
    elseif (s == "Good")
        score = 1;
    end
    return score;
end

"""
    convertcreditbehavior(s::Any) -> Int64

Convert a `Payment_Behaviour` value to an integer from `1` to `6`: the low-spending levels with
small, medium, and large payments are `1` to `3`, and the high-spending levels are `4` to `6`.
"""
function convertcreditbehavior(s::Any)::Int64

    score = nothing;
    if (s == "Low_spent_Small_value_payments")
        score = 1;
    elseif (s == "Low_spent_Medium_value_payments")
        score = 2;
    elseif (s == "Low_spent_Large_value_payments")
        score = 3;
    elseif (s == "High_spent_Small_value_payments")
        score = 4;
    elseif (s == "High_spent_Medium_value_payments")
        score = 5;
    elseif (s == "High_spent_Large_value_payments")
        score = 6;
    end
    return score;
end
