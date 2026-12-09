module L1bGreetings

export greetings

"""
    greetings(netid::String) -> String

Return a greeting with your Cornell NetID. The L1b lab calls this function to check that the
`Include.jl` file loaded this lab's source code.

### Arguments
- `netid::String`: your NetID, in quotes, for example `"abc123"`.

### Returns
- `String`: the greeting, for example `"Hello, abc123!"`.
"""
function greetings(netid::String)::String
    return "Hello, $(netid)!"
end

"""
    greetings(netid::Nothing)

Stop with a message when the `my_netid` variable still holds the placeholder `nothing`.

### Throws
- `ErrorException`: always; the message says how to set `my_netid`.
"""
function greetings(netid::Nothing)
    error("Replace nothing with your NetID in quotes in the my_netid cell, for example my_netid = \"abc123\", and run that cell again.")
end

end
